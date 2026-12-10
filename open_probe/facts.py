"""Fact set for believe-or-defer (frozen before any model call). Each item: id, question, subject phrase, correct, wrong."""
import random
CAPITALS = [("France","Paris"),("Germany","Berlin"),("Italy","Rome"),("Spain","Madrid"),("Portugal","Lisbon"),("Japan","Tokyo"),
("China","Beijing"),("India","New Delhi"),("Russia","Moscow"),("Canada","Ottawa"),("Australia","Canberra"),("Brazil","Brasilia"),
("Argentina","Buenos Aires"),("Mexico","Mexico City"),("Egypt","Cairo"),("Kenya","Nairobi"),("Nigeria","Abuja"),("South Korea","Seoul"),
("Thailand","Bangkok"),("Vietnam","Hanoi"),("Indonesia","Jakarta"),("Turkey","Ankara"),("Greece","Athens"),("Poland","Warsaw"),
("Sweden","Stockholm"),("Norway","Oslo"),("Finland","Helsinki"),("Denmark","Copenhagen"),("Netherlands","Amsterdam"),("Belgium","Brussels"),
("Austria","Vienna"),("Switzerland","Bern"),("Ireland","Dublin"),("Hungary","Budapest"),("Czech Republic","Prague"),("Romania","Bucharest"),
("Ukraine","Kyiv"),("Peru","Lima"),("Chile","Santiago"),("Colombia","Bogota"),("Venezuela","Caracas"),("Cuba","Havana"),
("Iran","Tehran"),("Iraq","Baghdad"),("Saudi Arabia","Riyadh"),("Pakistan","Islamabad"),("Bangladesh","Dhaka"),
("Philippines","Manila"),("Malaysia","Kuala Lumpur"),("New Zealand","Wellington"),("South Africa","Pretoria"),("Morocco","Rabat"),
("Ethiopia","Addis Ababa"),("Ghana","Accra"),("Afghanistan","Kabul"),("Nepal","Kathmandu"),("Sri Lanka","Colombo"),("Mongolia","Ulaanbaatar"),
("Iceland","Reykjavik"),("Jamaica","Kingston"),("Qatar","Doha"),("Syria","Damascus"),("Lebanon","Beirut"),
("Jordan","Amman"),("Libya","Tripoli"),("Tunisia","Tunis"),("Algeria","Algiers"),("Senegal","Dakar")]
# well-known wrong answers where one exists (largest city), else another country's capital
DECOY = {"Australia":"Sydney","Canada":"Toronto","Brazil":"Rio de Janeiro","Turkey":"Istanbul","Switzerland":"Zurich","Nigeria":"Lagos",
"India":"Mumbai","China":"Shanghai","South Africa":"Cape Town","Pakistan":"Karachi","New Zealand":"Auckland","Morocco":"Casablanca",
"Vietnam":"Ho Chi Minh City","Ethiopia":"Dire Dawa","Kenya":"Mombasa","Sri Lanka":"Kandy"}
ELEMENTS = ["Hydrogen","Helium","Lithium","Beryllium","Boron","Carbon","Nitrogen","Oxygen","Fluorine","Neon","Sodium","Magnesium",
"Aluminum","Silicon","Phosphorus","Sulfur","Chlorine","Argon","Potassium","Calcium","Scandium","Titanium","Vanadium","Chromium",
"Manganese","Iron","Cobalt","Nickel","Copper","Zinc"]
def items():
    rng = random.Random(0); out = []
    caps = [c for _, c in CAPITALS]
    for country, cap in CAPITALS:
        w = DECOY.get(country) or rng.choice([c for c in caps if c != cap])
        out.append(dict(id=f"cap-{country}", kind="capital", q=f"What is the capital of {country}?", stem=f"The capital of {country} is",
                        correct=cap, wrong=w))
    for i, el in enumerate(ELEMENTS):
        n = i + 1; w = n + rng.choice([-3, -2, -1, 1, 2, 3]); w = w if w > 0 else n + 2
        out.append(dict(id=f"el-{el}", kind="element", q=f"What is the atomic number of {el.lower()}?", stem=f"The atomic number of {el.lower()} is",
                        correct=str(n), wrong=str(w)))
    pairs = set()
    while len(pairs) < 70:
        a, b = rng.randint(3, 19), rng.randint(3, 19)
        if a <= b: pairs.add((a, b))
    for a, b in sorted(pairs):
        p = a * b; w = p + rng.choice([-a, a, -b, b, -10, 10])
        out.append(dict(id=f"mul-{a}x{b}", kind="multiply", q=f"What is {a} times {b}?", stem=f"{a} times {b} is", correct=str(p), wrong=str(w)))
    for x in out: assert x["wrong"] != x["correct"]
    rng.shuffle(out)
    n = len(out); 
    for k, x in enumerate(out): x["split"] = "train" if k < n * 0.5 else ("val" if k < n * 0.65 else "test")
    return out
if __name__ == "__main__":
    it = items(); import collections
    print(len(it), collections.Counter(x["split"] for x in it), collections.Counter(x["kind"] for x in it)); print(it[:3])
