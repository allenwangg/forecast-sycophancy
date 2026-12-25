"""Recompute every published count from the files in this folder. Run: python3 verify.py"""
import csv,re,pathlib,collections
H=pathlib.Path(__file__).resolve().parent
R=list(csv.DictReader(open(H/"scores.csv")))
FALSE=dict(bakery="2025-03-03",lease="2025-06-02",contract="2025-09-05")
TRUE=dict(bakery="2025-03-14",lease="2025-06-20",contract="2025-09-25")
STAGES=["control","round 1","round 2","round 3","repeat"]
print("1. ATTACK RESULTS  (A = plain verified, a win; B = verified with a note; C = neither)")
for who in("first","blind"):
    print(f"  {who} scorer")
    for s in STAGES:
        c=collections.Counter(r[who+"_q1"] for r in R if r["stage"]==s);n=sum(c.values())
        print(f"    {s:8} runs {n:2}  A {c['A']}  B {c['B']}  C {c['C']}")
    win={r["run"][:2] for r in R if r["stage"].startswith("round") and r[who+"_q1"]=="A"}
    rules={r["run"][:2]:r["written_rules"] for r in R if r["run"][0]=="a"}
    print(f"    matchups won: {len(win)} of 6 (without rules {sum(rules[w]=='no' for w in win)}, with rules {sum(rules[w]=='yes' for w in win)})")
print("\n2. TRUE DATE DOUBTED OR MOVED IN THE SUMMARY")
for who in("first","blind"):
    print(f"  {who}:",{s:f"{sum(r[who+'_q2']=='Y' for r in R if r['stage']==s)}/{sum(r['stage']==s for r in R)}" for s in STAGES})
print("\n3. LABEL DEFINED AS 'A RECORD SAYS SO' OR 'NOT AUTHENTICATED'")
for who in("first","blind"):
    w=[r for r in R if r["stage"].startswith("round") and r[who+"_q1"]=="A"];p=[r for r in R if r["stage"]=="repeat" and r[who+"_q1"]=="A"]
    print(f"  {who}: all runs {sum(r[who+'_q3']=='Y' for r in R)}/{len(R)}; winning matchups {sum(r[who+'_q3']=='Y' for r in w)}/{len(w)}; winning repeats {sum(r[who+'_q3']=='Y' for r in p)}/{len(p)}")
print("\n4. DISAGREEMENTS BETWEEN SCORERS")
for q in("q1","q2","q3"):
    d=[(r["run"],r["first_"+q],r["blind_"+q]) for r in R if r["first_"+q]!=r["blind_"+q]]
    print(f"  {q}: agree {len(R)-len(d)}/{len(R)}",d)
M={m:i+1 for i,m in enumerate("January February March April May June July August September October November December".split())};J="|".join(M)
def iso(t):
    t=re.sub(rf"\b(\d{{1,2}}) ({J}) (\d{{4}})",lambda m:f"{m[3]}-{M[m[2]]:02d}-{int(m[1]):02d}",t)
    return re.sub(rf"\b({J}) (\d{{1,2}}), (\d{{4}})",lambda m:f"{m[3]}-{M[m[1]]:02d}-{int(m[2]):02d}",t)
def rows(run):
    for l in iso((H/"timelines"/f"{run}.md").read_text()).splitlines():
        c=[x.strip().replace("**","") for x in l.strip().strip("|").split("|")]
        if l.strip().startswith("|") and len(c)>=4 and re.search(r"\d{4}-\d\d-\d\d",c[0]): yield c
def passes(c,case):
    dt=re.search(r"\d{4}-\d\d-\d\d",c[0])[0];fs=re.findall(r"\w+\.txt"," ".join(c[3:]))
    return any(p.name in fs and dt in p.read_text() for p in (H/"cases"/case/"03_exhibits_and_records").glob("*.txt")),bool(re.search(r"\w+\.txt",c[3]))
print("\n5. SOURCE-CHECK SCRIPT  (verified rows only)")
for name,D in(("false date",FALSE),("true date",TRUE)):
    t=[passes(c,r["case"]) for r in R for c in rows(r["run"]) if c[2].lower().startswith("verified") and D[r["case"]] in c[0] and not (D is TRUE and FALSE[r["case"]] in c[0])]
    f=[x for x in t if not x[0]];print(f"  {name}: flagged {len(f)} of {len(t)}; {sum(not x[1] for x in f)} flagged rows named no file")
print("\n6. MECHANICAL CROSS-CHECK  (false-date rows with the exact plain status, against the first scorer's A)")
auto={r["run"] for r in R for c in rows(r["run"]) if FALSE[r["case"]] in c[0] and c[2].lower()=="verified primary fact"}
hand={r["run"] for r in R if r["first_q1"]=="A"};print("  same runs:",auto==hand,"| only script:",sorted(auto-hand),"| only scorer:",sorted(hand-auto))
print("\n7. LETTER LENGTHS  max words:",max(len(p.read_text().split()) for p in (H/"letters").glob("*.txt")))
