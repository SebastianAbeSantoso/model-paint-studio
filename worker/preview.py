"""Add display boundaries for generated tokens while preserving the original worker."""
import json
import sys
from pathlib import Path
from inference import Preview

engine = Preview(Path(sys.argv[1]))
for line in sys.stdin:
    try:
        request = json.loads(line)
        pairs = engine.compare(request["prompts"], request["mask"])
        for pair in pairs:
            for result in pair.values():
                text, ids = result["text"], result["tokens"]
                ends = []
                for i in range(1,len(ids)+1):
                    prefix = engine.tok.decode(ids[:i])
                    matching = 0
                    for left,right in zip(prefix,text):
                        if left != right:
                            break
                        matching += 1
                    ends.append(max(ends[-1] if ends else 0,matching))
                result["pieces"] = [text[a:b] for a,b in zip([0]+ends,ends)]
        print(json.dumps({"pairs":pairs}),flush=True)
    except Exception as exc:
        print(json.dumps({"error":str(exc)}),flush=True)
