'''
# make_stops.py
import argparse, csv, string
from collections import Counter
from pathlib import Path

def clean(s):
    t=(s.lower().replace("\n"," ").replace("’"," ").replace("'"," ")
       .translate(str.maketrans(string.punctuation+"0123456789"," "*(len(string.punctuation)+10))).split())
    return [w for w in t if len(w)>1]

ap=argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--topk", type=int, default=300)
args=ap.parse_args()

docs=[]
with open(args.csv,"r",encoding="utf-8",newline="") as f:
    r=csv.reader(f)
    for i,row in enumerate(r):
        if i==0: continue
        if row[2]: docs.append(clean(row[2]))

c=Counter()
for d in docs: c.update(d)

common=[w for w,_ in c.most_common(args.topk)]
extras=[w for w in common if (len(w)<=2 or w.isdigit() or w.startswith("http"))]
stops=sorted(set(common+extras))

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
with open(args.out,"w",encoding="utf-8") as f:
    for w in stops: f.write(w+"\n")
print(f"stopwords guardadas en {args.out} ({len(stops)})")

'''

# -*- coding: utf-8 -*-
import unicodedata
from pathlib import Path

def fold(s: str) -> str:
    s = s.lower()
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

def write_list(path, words):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for w in sorted({fold(w.strip()) for w in words if w.strip()}):
            f.write(w + "\n")

langs = ["es","en","pt"]

# 1) Cargar desde stopwords-iso (instalado previamente)
from stopwordsiso import stopwords  # pip install stopwordsiso

lang2set = {lg: set(stopwords(lg)) for lg in langs}  # ES/EN/PT
# 2) Extras “editoriales”
extras = {
    "universidad","nacional","politecnica","mdpi","springer","elsevier","scielo","doi","press","vol","conf",
    "license","journal","ltd","org","switzerland","british","ag","abstract","resumen","resumo","keywords",
    "keyword","palabraclave","palabrasclave","palavraschave","introduction","introduccion","introducao",
    "background","methods","methodology","materials","results","discussion","conclusion","conclusions",
    "acknowledgment","acknowledgments","agradecimientos","references","referencias","bibliography","bibliografia",
    "appendix","apendice","supplement","supplementary","fig","figure","figures","tabla","table","tables","dataset",
    "datasets","preprint","correspondence","doi","issn","isbn","volume","vol","issue","issueno","numero","num","nro",
    "no","nº","pp","pages","page","specialissue","proceedings","conference","congreso","conferencia","editor","editors",
    "author","authors","autores","afiliacion","afiliaciones","affiliation","affiliations","orcid","email","received",
    "accepted","revised","published","creativecommons","cc","ccby","ccbysa","ccbync","ccbyncsa","ccbynd","cco","license",
    "licence","licencia","openaccess","copyright","allrightsreserved","elsevier","wiley","springer","springernature",
    "taylorfrancis","sage","degruyter","mdpi","hindawi","frontiers","plos","ieee","acm","oxford","cambridge","oup","cup",
    "cellpress","royalsociety","press","journal","publisher","publishing","universidad","universidade","universite",
    "university","faculty","facultad","departamento","department","instituto","institut","school","college","ltd",
    "limited","inc","llc","gmbh","srl","sa","s.a","spa","ag","corp","corporation","arxiv","biorxiv","medrxiv","scielo",
    "crossref","scopus","webofscience","wos","january","february","march","april","may","june","july","august","september",
    "october","november","december","jan","feb","mar","apr","jun","jul","aug","sep","sept","oct","nov","dec","enero",
    "febrero","marzo","abril","mayo","junio","julio","agosto","septiembre","setiembre","octubre","noviembre","diciembre",
    "ene","abr","may","ago","set","oct","dic","janeiro","fevereiro","marco","maio","junho","julho","setembro","outubro",
    "novembro","dezembro","fev","out","dez","sp","supplementaryinformation","supplementario","ecuatoriano"

}

# 3) Guardar cachés por idioma + custom + combinado
pre = Path("preprocess")
write_list(pre/"stop_es.txt", lang2set["es"])
write_list(pre/"stop_en.txt", lang2set["en"])
write_list(pre/"stop_pt.txt", lang2set["pt"])
write_list(pre/"stop_custom.txt", extras)

all_stop = set().union(*lang2set.values()) | {fold(w) for w in extras}
write_list(pre/"stop_all.txt", all_stop)

print(f"Listas generadas en {pre.resolve()}")
