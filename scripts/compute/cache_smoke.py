"""Check the pinned JAX bounded-cache API without using a GPU."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import jax
from jax._src.lru_cache import LRUCache

parser = argparse.ArgumentParser()
parser.add_argument("--cache-dir", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.cache_dir.mkdir(parents=True, exist_ok=True)
args.cache_dir.chmod(0o700)
cache = LRUCache(str(args.cache_dir), max_size=1024)
cache.put("probe", b"cache-ok")
assert cache.get("probe") == b"cache-ok"
result = {"jax": jax.__version__, "filelock": importlib.metadata.version("filelock"),
          "bounded_cache_put_get": "passed", "max_size_bytes": 1024,
          "gpu_used": False}
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
