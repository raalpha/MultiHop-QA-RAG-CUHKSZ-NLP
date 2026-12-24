"""B's generation modules. Importing this file does not call a paid API."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


class OutputFormatError(ValueError):
    pass


def prompt(name):
    return (ROOT / 'prompts' / f'{name}.txt').read_text(encoding='utf-8')


def prompt_hashes():
    return {name: hashlib.sha256(prompt(name).encode()).hexdigest()
            for name in ('draft', 'critic', 'repair', 'judge', 'judge_evidence',
                         'judge_grounding', 'judge_correctness', 'judge_adjudicate')}


class LLMClient:
    """Reuse A's model/base URL settings. Never serialize the key or raw errors."""
    def __init__(self, judge=False):
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / '.env', encoding='utf-8-sig', interpolate=False)
        self.model = (os.getenv('JUDGE_MODEL') if judge else None) or os.getenv('PLANNER_MODEL') or 'Qwen/Qwen3.5-27B'
        self.base_url = ((os.getenv('JUDGE_BASE_URL') if judge else None)
                         or os.getenv('PLANNER_BASE_URL') or 'https://api.siliconflow.cn/v1')
        key = ((os.getenv('JUDGE_API_KEY') if judge else None) or os.getenv('SILICONFLOW_API_KEY', '')).strip()
        if not key:
            raise RuntimeError('Set SILICONFLOW_API_KEY in the local .env file')
        self.client = OpenAI(api_key=key, base_url=self.base_url, timeout=90, max_retries=1)

    def close(self):
        self.client.close()

    def complete(self, stage, payload, validator):
        messages = [{'role': 'system', 'content': prompt(stage)},
                    {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
        usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        start = perf_counter()
        for attempt in range(2):
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=0,
                max_tokens=(512 if stage == 'judge_correctness' else
                            2048 if stage == 'critic' or stage.startswith('judge') else 1024),
                response_format={'type': 'json_object'},
                extra_body={'enable_thinking': False})
            if response.usage:
                for key in usage:
                    usage[key] += getattr(response.usage, key, 0) or 0
            try:
                if not response.choices or response.choices[0].finish_reason == 'length':
                    raise OutputFormatError('Missing or truncated output')
                data = json.loads(response.choices[0].message.content or '')
                data = validator(data)
                return data, {'latency_ms': (perf_counter() - start) * 1000,
                              'token_usage': usage, 'attempts': attempt + 1, 'model': self.model}
            except (ValueError, TypeError, KeyError) as exc:
                if attempt:
                    failure = OutputFormatError(f'{stage}: invalid structured output after two attempts')
                    failure.details = {'stage': stage, 'validation_error': str(exc)[:300],
                                       'raw_response': (response.choices[0].message.content
                                                        if response.choices else None)}
                    failure.stats = {'latency_ms': (perf_counter() - start) * 1000,
                                     'token_usage': usage, 'attempts': 2, 'model': self.model}
                    raise failure from exc
                messages.append({'role': 'user', 'content':
                                 'Return the required JSON schema with correct field types. '
                                 'Do not add fields or invent evidence references. '
                                 'Validation problem: ' + str(exc)[:200]})


def validate_answer(data):
    if not isinstance(data, dict) or set(data) != {'answer', 'abstained', 'claims'}:
        raise OutputFormatError('Expected answer, abstained, claims')
    if not isinstance(data['answer'], str) or not data['answer'].strip():
        raise OutputFormatError('answer must be nonempty')
    if type(data['abstained']) is not bool or not isinstance(data['claims'], list):
        raise OutputFormatError('Invalid answer field types')
    if data['abstained'] and data['answer'] != 'Insufficient evidence':
        raise OutputFormatError('Abstention requires answer="Insufficient evidence"')
    if not data['abstained'] and not data['claims']:
        raise OutputFormatError('A non-abstaining answer needs claims')
    for claim in data['claims']:
        if (not isinstance(claim, dict) or set(claim) != {'text', 'citations'}
                or not isinstance(claim['text'], str) or not claim['text'].strip()
                or not isinstance(claim['citations'], list)
                or any(not isinstance(x, str) for x in claim['citations'])
                or len(set(claim['citations'])) != len(claim['citations'])):
            raise OutputFormatError('Invalid claim')
    return data


ISSUE_KINDS = {'unsupported_claim', 'contradiction', 'invalid_citation',
               'missing_citation', 'wrong_version', 'incomplete_reasoning'}


def validate_critic(data, claim_count):
    if (not isinstance(data, dict) or set(data) != {'passed', 'issues'}
            or type(data['passed']) is not bool or not isinstance(data['issues'], list)):
        raise OutputFormatError('Invalid critic report')
    for issue in data['issues']:
        if not isinstance(issue, dict) or set(issue) != {'kind', 'claim_index', 'detail', 'suggested_citations'}:
            raise OutputFormatError('Invalid issue fields')
        index = issue['claim_index']
        if (issue['kind'] not in ISSUE_KINDS
                or (index is not None and (type(index) is not int or not 0 <= index < claim_count))
                or not isinstance(issue['detail'], str)
                or not isinstance(issue['suggested_citations'], list)
                or any(not isinstance(x, str) for x in issue['suggested_citations'])):
            raise OutputFormatError('Invalid issue')
    if data['passed'] != (len(data['issues']) == 0):
        raise OutputFormatError('passed conflicts with issues')
    return data


def evidence_payload(retrieval):
    """Allowlist public fields: never pass gold answers, refs, or labels to the LLM."""
    version = retrieval['corpus_version']
    evidence = []
    for doc in retrieval['evidence']:
        chunk = doc['chunk_id']
        visible = doc.get('visible_sentence_ids')
        evidence.append({'title': doc['title'], 'sentences': [
            {'ref': f'{version}:{chunk}:{i}', 'text': text}
            for i, text in enumerate(doc['sentences']) if visible is None or i in visible]})
    evidence = [doc for doc in evidence if doc['sentences']]
    return {'question': retrieval['question'], 'evidence': evidence}


def reference_map(payload):
    return {s['ref']: {'title': doc['title'], 'text': s['text']}
            for doc in payload['evidence'] for s in doc['sentences']}


def citation_issues(answer, payload):
    available = reference_map(payload)
    issues = []
    for index, claim in enumerate(answer['claims']):
        if not claim['citations']:
            issues.append(dict(kind='missing_citation', claim_index=index,
                               detail='Claim has no citation', suggested_citations=[]))
        for ref in claim['citations']:
            if ref not in available:
                issues.append(dict(kind='invalid_citation', claim_index=index,
                                   detail=f'Unavailable reference: {ref}', suggested_citations=[]))
    return issues


def validate_repair(data, payload):
    validate_answer(data)
    if citation_issues(data, payload):
        raise OutputFormatError('Repaired claims must cite available evidence sentences')
    return data


def render(answer):
    lines = [answer['answer']]
    lines += [f"{c['text']} " + ' '.join(f'[{r}]' for r in c['citations'])
              for c in answer['claims']]
    return '\n'.join(lines)


class GenerationPipeline:
    def __init__(self, client):
        self.client = client

    def run(self, retrieval, review=True, draft_bundle=None):
        start = perf_counter()
        payload = evidence_payload(retrieval)
        if draft_bundle is None:
            draft, draft_meta = self.client.complete('draft', payload, validate_answer)
        else:
            draft, draft_meta = draft_bundle
            validate_answer(draft)
        stages = {'draft': draft_meta}
        final, report, repaired = draft, None, False
        repair_failure = None
        if review:
            report, stages['critic'] = self.client.complete(
                'critic', {**payload, 'draft': draft},
                lambda data: validate_critic(data, len(draft['claims'])))
            # Deterministic checks cannot be overridden by an optimistic LLM critic.
            issues = citation_issues(draft, payload)
            if issues:
                report = {'passed': False, 'issues': report['issues'] + issues}
            if not report['passed']:
                try:
                    final, stages['repair'] = self.client.complete(
                        'repair', {**payload, 'draft': draft, 'critic_report': report},
                        lambda data: validate_repair(data, payload))
                    repaired = True
                except OutputFormatError as exc:
                    # Preserve the failed attempt and its cost; never publish a malformed repair.
                    if not hasattr(exc, 'stats'):
                        raise
                    stages['repair'] = exc.stats
                    repair_failure = exc.details
                    final = {'answer': 'Insufficient evidence', 'abstained': True, 'claims': []}
        return {'draft': draft, 'final': final, 'draft_answer': render(draft),
                'final_answer': render(final), 'critic_report': report, 'repaired': repaired,
                'repair_failure': repair_failure,
                'citations': list(dict.fromkeys(r for c in final['claims'] for r in c['citations'])),
                'final_citation_issues': citation_issues(final, payload),
                'module_stats': stages,
                'generation_token_usage': {key: sum(s['token_usage'].get(key, 0) for s in stages.values())
                                           for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
                'generation_latency_ms': sum(s['latency_ms'] for s in stages.values()),
                'execution_latency_ms': (perf_counter() - start) * 1000,
                'draft_reused': draft_bundle is not None}
