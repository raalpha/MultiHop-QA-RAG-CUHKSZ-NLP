"""Persist successful paid stages before the next stage starts.

Unused by the initial development run; available for the frozen final runner.
Never stores credentials or raw SDK exception strings.
"""
import copy
import hashlib
import json
import threading
from concurrent.futures import Future
from generation.core import prompt


class CallStore:
    def __init__(self, root):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.pending = {}

    def complete(self, client, stage, payload, validator):
        signature = {'model': client.model, 'base_url': client.base_url,
                     'stage': stage, 'prompt': prompt(stage), 'payload': payload}
        name = hashlib.sha256(json.dumps(signature, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        path = self.root / f'{name}.json'
        with self.lock:
            future = self.pending.get(name)
            owner = future is None
            if owner:
                future = Future()
                self.pending[name] = future
        if not owner:
            data, stats = future.result()
            return validator(copy.deepcopy(data)), {**copy.deepcopy(stats), 'cache_hit': True}
        try:
            if path.exists():
                saved = json.loads(path.read_text(encoding='utf-8'))
                data, stats = validator(saved['output']), saved['stats']
                stats = {**stats, 'cache_hit': True}
            else:
                data, stats = client.complete(stage, payload, validator)
                stats = {**stats, 'cache_hit': False, 'call_id': name}
                partial = path.with_suffix('.tmp')
                partial.write_text(json.dumps({'stage': stage, 'input_sha256': name,
                    'output': data, 'stats': stats}, ensure_ascii=False), encoding='utf-8')
                partial.replace(path)
            future.set_result((copy.deepcopy(data), copy.deepcopy(stats)))
            return data, stats
        except Exception as exc:
            record = {'stage': stage, 'input_sha256': name, 'error_type': type(exc).__name__}
            if hasattr(exc, 'details'):
                record.update(details=exc.details, stats=exc.stats)
            with self.lock, (self.root / 'failures.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
            future.set_exception(exc)
            raise


class StoredClient:
    def __init__(self, client, store):
        self.client, self.store = client, store
        self.model, self.base_url = client.model, client.base_url

    def complete(self, stage, payload, validator):
        return self.store.complete(self.client, stage, payload, validator)

    def close(self):
        self.client.close()
