"""kvbranch's server against mlx-lm's: 8 requests at once, about 3,900 tokens each, 80% of it shared.

    python experiments/server_benchmark.py kvbranch 1
    python experiments/server_benchmark.py mlx-lm 1

Each call starts a fresh server, sends the 8 requests, and prints one JSON line. The second argument picks the
prompts. Laptop speed drifts, so alternate the two servers and compare runs with the same number.
"""
import glob, json, os, random, subprocess, sys, tempfile, threading, time, urllib.request
who,seed=sys.argv[1],int(sys.argv[2]); R=os.getcwd(); M=R+"/models/Qwen3-8B-4bit"; port=8200+seed
cmd=[sys.executable, "-m"]+(["kvbranch.server"] if who=="kvbranch" else ["mlx_lm","server"])+["--model",M,"--port",str(port)]
log = open(os.path.join(tempfile.gettempdir(), f"bench_{who}_{seed}.log"), "w")
env = {**os.environ, "MLX_MPI_LIBNAME": "/nonexistent"}  # mlx-lm's server exits if it finds an MPI other than Open MPI
p = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
import mlx_lm
from mlx_lm.utils import load_tokenizer
from pathlib import Path
tok=load_tokenizer(Path(M)); src=tok.encode("".join(open(f).read() for f in sorted(glob.glob(os.path.join(os.path.dirname(mlx_lm.__file__), "models", "[a-g]*.py")))))
rnd=random.Random(seed); at=rnd.randrange(0,len(src)-20000)
shared=tok.encode(f"Run {seed}. ")+src[at:at+3110]; prompts=[tok.decode(shared+src[at+4000+i*800:at+4000+i*800+780])+f"\n\nSummarize part {i}." for i in range(8)]
url=f"http://127.0.0.1:{port}/v1/"
def call(prompt,n):
    b={"model":M,"messages":[{"role":"user","content":prompt}],"max_tokens":n,"temperature":0,"stream":True,"stream_options":{"include_usage":True}}
    t=time.time(); r=urllib.request.urlopen(urllib.request.Request(url+"chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600)
    first=None; u=None
    for line in r:
        if line.startswith(b"data: {"):
            d=json.loads(line[6:]); u=d.get("usage") or u
            if first is None and d.get("choices") and any((d["choices"][0].get("delta") or {}).get(k) for k in ("content","reasoning","reasoning_content")): first=time.time()-t
    return first,time.time()-t,u
for _ in range(120):
    try: urllib.request.urlopen(url+"models",timeout=2); break
    except Exception: time.sleep(.5)
call("hi",4); out=[None]*8; t0=time.time()
ts=[threading.Thread(target=lambda i=i: out.__setitem__(i,call(prompts[i],64))) for i in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]
wall=time.time()-t0; foot=subprocess.run(["footprint","-p",str(p.pid)],capture_output=True,text=True).stdout
peak=[l.strip() for l in foot.splitlines() if "phys_footprint" in l]
p.terminate(); p.wait()
print(json.dumps({"who":who,"seed":seed,"wall_s":round(wall,1),"first_token_s":sorted(round(o[0],1) for o in out),"prompt_tokens":out[0][2]["prompt_tokens"],"out":sum(o[2]["completion_tokens"] for o in out),"cached":[(o[2].get("prompt_tokens_details") or {}).get("cached_tokens") for o in out],"mem":peak}),flush=True)
