import hashlib,json,os
from dotenv import load_dotenv
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

load_dotenv(Path(__file__).with_name(".env"), encoding="utf-8-sig", interpolate=False)

LOCAL_MODEL = "local-minilm"
SILICON_URL = "https://api.siliconflow.cn/v1"

def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines()]

class Encoder:
    def __init__(self):
        self.name = os.getenv("EMBEDDING_MODEL", LOCAL_MODEL).strip()
        if not self.name:
            raise ValueError("EMBEDDING_MODEL cannot be empty")
        self.client = None
        if self.name != LOCAL_MODEL:
            from openai import OpenAI
            url = os.getenv("EMBEDDING_BASE_URL", SILICON_URL).strip().rstrip("/")
            key = os.getenv("EMBEDDING_API_KEY", "").strip()
            if url == SILICON_URL and not key:
                key = os.getenv("SILICONFLOW_API_KEY", "").strip()
            if not url or not key:
                raise RuntimeError("Set EMBEDDING_BASE_URL and EMBEDDING_API_KEY in .env")
            self.client = OpenAI(api_key=key, base_url=url, timeout=60, max_retries=2)
            self.key = hashlib.sha256(json.dumps([url,self.name,"api-l2-v1"]).encode()).digest()
            return
        root=Path('models/minilm')
        self.tok=Tokenizer.from_file(str(root/'tokenizer.json'))
        self.tok.enable_truncation(max_length=256)
        self.tok.enable_padding()
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=4
        self.model=ort.InferenceSession(str(root/'model.onnx'),opt,providers=['CPUExecutionProvider'])
        self.key=hashlib.sha256((root/'model.onnx').read_bytes()+(root/'tokenizer.json').read_bytes()).digest()

    def encode(self,texts):
        if self.client is not None:
            response = self.client.embeddings.create(
                model=self.name, input=texts, encoding_format="float")
            rows = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in rows] != list(range(len(texts))):
                raise ValueError("Embedding API returned missing or duplicate indices")
            vectors = np.asarray([item.embedding for item in rows], dtype=np.float32)
            if vectors.ndim != 2 or not np.isfinite(vectors).all():
                raise ValueError("Invalid embedding matrix")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("Invalid embedding norm")
            return vectors / norms
        batch=self.tok.encode_batch(texts)
        mask=np.array([t.attention_mask for t in batch],dtype=np.int64)
        feeds=dict(input_ids=np.array([t.ids for t in batch],dtype=np.int64),
                   attention_mask=mask,token_type_ids=np.zeros_like(mask))
        x=self.model.run(None,feeds)[0]
        pooled=(x*mask[:,:,None].astype('float32')).sum(1)
        return pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-8)

    def index(self,path,docs):
        key=hashlib.sha256(self.key+(b'mean256-v1' if self.client is None else b'api')+(path/'docs.jsonl').read_bytes()).hexdigest()
        cache=path/(key+'.npy')
        if cache.exists():
            mat = np.load(cache, allow_pickle=False)
            if mat.ndim != 2 or len(mat) != len(docs) or not np.isfinite(mat).all():
                raise ValueError(f"Invalid embedding cache: {cache}")
            return mat
        if self.client is not None and __name__ != "__main__":
            raise FileNotFoundError(f"Missing {self.name} index: {cache}. Check .env or run python vectors.py to rebuild via API.")
        texts=[d['title']+' : '+d['text'] for d in docs]
        order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
        mat=np.vstack([self.encode([texts[i] for i in order[j:j+24]]) for j in range(0,len(order),24)])
        mat=mat[np.argsort(order)]
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(dir=path, delete=False) as tmp:
            np.save(tmp,mat)
        Path(tmp.name).replace(cache)
        return mat

if __name__=='__main__':
    encoder=Encoder()
    for v in ('v1','v2'):
        p=Path('data/processed/wiki')/v
        print(v,encoder.index(p,read(p/'docs.jsonl')).shape,flush=True)
