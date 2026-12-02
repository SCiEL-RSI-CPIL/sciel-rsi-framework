"""OpenAI-compatible /v1/embeddings for the world model's code embeddings, on CPU when the host has no GPU.

    python scripts/embedding_server.py --port 8001 --threads 6

Last-token pooling and unit norm, as Qwen3-Embedding is meant to be read; inputs past --max-tokens are truncated.
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model = model.to(device).eval()
    lock = threading.Lock()

    def embed(texts):
        out = []
        with lock, torch.no_grad():
            for start in range(0, len(texts), args.batch):
                batch = tokenizer(texts[start:start + args.batch], padding=True, truncation=True,
                                  max_length=args.max_tokens, return_tensors="pt").to(device)
                hidden = model(**batch).last_hidden_state[:, -1]
                out.extend(F.normalize(hidden.float(), dim=-1).cpu().tolist())
        return out

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path.rstrip("/") != "/v1/embeddings":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
            data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(embed(texts))]
            raw = json.dumps({"object": "list", "data": data, "model": args.model}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_):
            pass

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
