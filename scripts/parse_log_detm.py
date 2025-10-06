#!/usr/bin/env python3
import re, csv, argparse, math

p=argparse.ArgumentParser()
p.add_argument("--log", required=True)
p.add_argument("--out", default="metrics.csv")
args=p.parse_args()

pat_epoch = re.compile(r"(?:^|\s)(?:epoch|Epoch)\D*?(\d+)")
# patrones flexibles (capturan números decimales)
pat_train = re.compile(r"(train[^:\n]*?)(ppl|perplex|loss|nll|kl)[^\d\-]*([-+]?\d+(?:\.\d+)?)", re.I)
pat_val   = re.compile(r"(val|valid)[^:\n]*?(ppl|perplex|loss|nll)[^\d\-]*([-+]?\d+(?:\.\d+)?)", re.I)
pat_lr    = re.compile(r"lr[^\d\-]*([-+]?\d+(?:\.\d+)?)", re.I)

rows, cur = [], {}
with open(args.log, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        m = pat_epoch.search(line)
        if m:
            # volcar época previa si existía
            if "epoch" in cur: rows.append(cur); cur={}
            cur["epoch"] = int(m.group(1))
        for patt, keypref in [(pat_train,"train_"), (pat_val,"val_")]:
            for mt in patt.finditer(line):
                met = mt.group(2).lower()
                val = float(mt.group(3))
                cur[f"{keypref}{met}"] = val
        mlr = pat_lr.search(line)
        if mlr:
            try: cur["lr"] = float(mlr.group(1))
            except: pass
# última
if "epoch" in cur: rows.append(cur)

# columnas ordenadas
metrics = ["epoch","train_ppl","val_ppl","train_perplex","val_perplex","train_loss","val_loss","train_nll","val_nll","train_kl","lr"]
with open(args.out,"w",newline="") as f:
    w=csv.DictWriter(f, fieldnames=metrics)
    w.writeheader()
    for r in rows: w.writerow({k:r.get(k,"") for k in metrics})

# mejor época por validación
def best_epoch(key):
    vals=[(r["epoch"], float(r[key])) for r in rows if key in r and not math.isnan(float(r[key]))]
    if not vals: return None
    return min(vals, key=lambda x: x[1])

best = best_epoch("val_ppl") or best_epoch("val_perplex") or best_epoch("val_loss") or best_epoch("val_nll")
print("Filas escritas:", len(rows))
print("Mejor época (valid):", best if best else "— no encontrada —")
print("CSV:", args.out)
