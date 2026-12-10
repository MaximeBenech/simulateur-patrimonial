import sys, os, copy
sys.path.insert(0, os.getcwd())
import numpy as np
from placement import Placement, Poche
from portefeuille import Portefeuille
import simulation

def approx(a, b, tol=1e-9): return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
def raises(exc, f):
    try: f()
    except exc: return True
    except Exception as e: print("   mauvaise exception:", type(e).__name__, e); return False
    return False
ok_all = True
def check(nom, cond):
    global ok_all
    ok_all &= bool(cond)
    print(("OK   " if cond else "FAIL ") + nom)

# ---------- T1-T3 : PS par placement
def det(p, annees=5, infl=0.0, ps=0.186):
    return simulation.projeter_deterministe(p, annees, infl, ps)
base = dict(nom="X", capital_initial=1000, versement_mensuel=100, taux_moyen=0.04)
h0 = det(Placement(**base, ps=False))[-1]
h1 = det(Placement(**base, taux_ps=0.3))[-1]
h2 = det(Placement(**base))[-1]                       # défaut ps_global=0.186
brut = h0["gain_nominal"]
check("T1 taux_ps propre appliqué (30 %)", approx(h1["gain_nominal"], brut * 0.7))
check("T2 défaut = ps_global (18.6 %) ; ps=False -> 0", approx(h2["gain_nominal"], brut * (1 - 0.186)))
check("T2b ps=False l'emporte sur taux_ps", approx(det(Placement(**base, ps=False, taux_ps=0.3))[-1]["gain_nominal"], brut))
neg = det(Placement(nom="N", capital_initial=1000, versement_mensuel=0, taux_moyen=-0.10, taux_ps=0.3))[-1]
neg0 = det(Placement(nom="N", capital_initial=1000, versement_mensuel=0, taux_moyen=-0.10, ps=False))[-1]
check("T3 une perte n'est pas réduite par les PS", approx(neg["gain_nominal"], neg0["gain_nominal"]) and neg["gain_nominal"] < 0)
check("T3b taux_ps hors [0,1[ refusé", raises(ValueError, lambda: Placement(**base, taux_ps=1.5)))

# ---------- T4-T6 : poches déterministes
simple = Placement(nom="S", capital_initial=5000, versement_mensuel=200, taux_moyen=0.03, frais=0.01, taux_ps=0.172)
for rebal in ("aucun", "annuel"):
    deux = Placement(nom="D", capital_initial=5000, versement_mensuel=200, frais=0.01, taux_ps=0.172, rebalancement=rebal,
                     poches=[Poche("a", 30, 0.03), Poche("b", 70, 0.03)])
    check(f"T4 deux poches identiques == placement simple (rebal={rebal})",
          all(approx(x["capital_nominal"], y["capital_nominal"]) and approx(x["gain_nominal"], y["gain_nominal"])
              for x, y in zip(det(simple, 8), det(deux, 8))))

pa = Poche("a", 25, 0.01, frais=0.002); pb = Poche("b", 75, 0.05, frais=0.01)
duo = Placement(nom="duo", capital_initial=8000, versement_mensuel=300, frais=0.003, taux_ps=0.0, poches=[pa, pb])
sa = Placement(nom="sa", capital_initial=8000 * .25, versement_mensuel=300 * .25, taux_moyen=0.01, frais=0.003, taux_ps=0.0)
sb = Placement(nom="sb", capital_initial=8000 * .75, versement_mensuel=300 * .75, taux_moyen=0.05, frais=0.003, taux_ps=0.0)
# frais poche : on les met dans un facteur équivalent pour les placements de référence
sa.frais = 1 - (1 - 0.003) * (1 - 0.002); sb.frais = 1 - (1 - 0.003) * (1 - 0.01)
hd = det(duo, 10)[-1]["capital_nominal"]; hs = det(sa, 10)[-1]["capital_nominal"] + det(sb, 10)[-1]["capital_nominal"]
check("T5 sans rééquilibrage : poches = somme de placements indépendants", approx(hd, hs, 1e-9))
rb = Placement(nom="rb", capital_initial=8000, versement_mensuel=300, taux_ps=0.0, rebalancement="annuel", poches=[pa, pb])
hist = det(rb, 6)
w = rb.poids_poches()
check("T6 rééquilibrage annuel : poids cibles rétablis chaque fin d'année",
      all(approx(h["poches_capital_reel"]["a"] / (h["capital_reel"]), w[0]) for h in hist))
hist_nr = det(duo, 6)
check("T6b sans rééquilibrage les poids dérivent", not approx(hist_nr[-1]["poches_capital_reel"]["a"] / hist_nr[-1]["capital_reel"], w[0], 1e-3))

# ---------- T7 : tirage corrélé des poches
rng = np.random.default_rng(1)
P = [Poche("n1", 1, 0.02, 0.10, "normale"), Poche("n2", 1, 0.05, 0.20, "normale"),
     Poche("t1", 1, 0.03, 0.15, "student", {"degres_liberte": 5}), Poche("t2", 1, 0.04, 0.12, "student", {"degres_liberte": 5}),
     Poche("c", 1, 0.0, 0.0), Poche("f", 1, 0.02, 0.10, "normale", plancher=0.0)]
C = np.eye(6); C[0, 1] = C[1, 0] = 0.3; C[2, 3] = C[3, 2] = 0.6; C[0, 2] = C[2, 0] = 0.4
A = simulation.facteur_correlation(C)
R = simulation.tirer_rendements_poches(P, A, (400000, 1), rng)[:, 0, :]
check("T7a moyennes ≈ taux_moyen", all(abs(R[:, k].mean() - P[k].taux_moyen) < 0.003 for k in range(4)))
check("T7b écarts-types ≈ volatilité (normale et student)", all(abs(R[:, k].std() - P[k].volatilite) / P[k].volatilite < 0.03 for k in range(4)))
emp = np.corrcoef(R[:, :4].T)
atten = np.sqrt(5 / 2) * 1.0 / 1.3293404 / np.sqrt(5 / 3)   # E[sqrt(nu/W)]/sqrt(E[nu/W]) pour nu=5
check("T7c corrélations : normale/normale et student/student (même nu) exactes",
      abs(emp[0, 1] - 0.3) < 0.01 and abs(emp[2, 3] - 0.6) < 0.01)
check(f"T7c' normale/student : atténuée du facteur théorique {atten:.3f} (0.4 -> {0.4 * atten:.3f})", abs(emp[0, 2] - 0.4 * atten) < 0.01)
check("T7d poche à volatilité 0 constante ; plancher respecté", np.all(R[:, 4] == 0.0) and R[:, 5].min() >= 0.0)
# dépendance de queue : Student partagé => krachs simultanés plus fréquents qu'avec deux Student indépendants
t1, t2 = R[:, 2], R[:, 3]
q1, q2 = np.quantile(t1, 0.01), np.quantile(t2, 0.01)
joint = np.mean((t1 < q1) & (t2 < q2))
g = np.random.default_rng(2)
ind = np.mean((g.standard_t(5, 400000) < np.quantile(g.standard_t(5, 400000), .01)) & (g.standard_t(5, 400000) < np.quantile(g.standard_t(5, 400000), .01)))
check(f"T7e krachs simultanés fréquents (joint {joint:.4f} vs indép. ≈{ind:.4f})", joint > 5 * max(ind, 1e-5))
check("T7f matrice incohérente refusée", raises(ValueError, lambda: simulation.facteur_correlation([[1, .9, -.9], [.9, 1, .9], [-.9, .9, 1]])))
check("T7g matrice parfaitement corrélée (singulière) acceptée", simulation.facteur_correlation([[1, 1], [1, 1]]) is not None)

# ---------- T8 : MC sans aucun aléa == déterministe
av = Placement(nom="AV", capital_initial=8000, versement_mensuel=194.24, frais=0.0, taux_ps=0.172,
               poches=[Poche("e", 66.34, 0.014, 0.0, plancher=0.0, frais=0.0), Poche("o", 22.43, 0.03, 0.0, frais=0.012), Poche("a", 11.23, 0.035, 0.0, frais=0.019)])
pf = Portefeuille(inflation_moyenne=0.02, inflation_volatilite=0.0, ps_global=0.186)
pf.ajouter_placement(av)
pf.projeter_deterministe(8); pf.projeter_monte_carlo(8, 50, rng=np.random.default_rng(0))
dh = av.historique
check("T8 MC sans aléa == déterministe (capital, gain, poches)",
      all(approx(av.resultats_mc["capital_reel"][0, i], dh[i]["capital_reel"]) and approx(av.resultats_mc["gain_reel"][0, i], dh[i]["gain_reel"])
          and approx(av.resultats_poches["o"][0, i], dh[i]["poches_capital_reel"]["o"]) for i in range(8)))

# ---------- T9 : plafond isolé
liv = Placement(nom="L", capital_initial=1000, versement_mensuel=100, taux_moyen=0.0, taux_ps=0.0, plafond=2000)
h = det(liv, 2)
check("T9 plafond : capital plafonné aux versements (taux 0)", approx(h[-1]["capital_nominal"], 2000))
liv.projeter_deterministe(2, 0.0, 0.0)
check("T9b excédent déterministe = 2400-1000 = 1400", approx(liv.excedent_deterministe, 1400.0) and approx(liv.historique[-1]["capital_nominal"], 2000.0))
check("T9c capital initial déjà au-dessus du plafond : rien accepté",
      approx(det(Placement(nom="L2", capital_initial=3000, versement_mensuel=100, taux_moyen=0.0, taux_ps=0.0, plafond=2000), 1)[-1]["capital_nominal"], 3000.0))
acc, ref = simulation.appliquer_plafond(np.array([[100.0] * 24]), 1000.0, 2000.0)
check("T9d appliquer_plafond : 10 mois acceptés puis 0", np.allclose(acc[0][:10], 100) and np.allclose(acc[0][10:], 0) and np.allclose(acc + ref, 100))

# ---------- T10 : plafond jamais atteint => identique au bit près
def construire(plafond_pel, plafond_la):
    pf = Portefeuille(inflation_moyenne=0.02, inflation_volatilite=0.01, ps_global=0.186)
    pf.ajouter_placement(Placement(nom="PEL", capital_initial=20660.18, versement_mensuel=289.58, versement_incertitude=300, taux_moyen=0.02, taux_ps=0.172, plafond=plafond_pel))
    pf.ajouter_placement(Placement(nom="LA", capital_initial=6461.93, versement_mensuel=137.68, versement_incertitude=50, taux_moyen=0.015, taux_ps=0.0, plafond=plafond_la))
    pf.ajouter_placement(Placement(nom="PEA", capital_initial=9437.07, versement_mensuel=856.74, versement_incertitude=200, taux_moyen=0.035, volatilite=0.15, loi_rendement="student", frais=0.006, taux_ps=0.186))
    return pf
a = construire(None, None); b = construire(1e9, 1e9)
for x in (a, b):
    x.projeter_deterministe(8); x.projeter_monte_carlo(8, 2000, rng=np.random.default_rng(5))
check("T10 plafond jamais atteint : déterministe et MC identiques au bit près",
      all(a.placements[i].historique == b.placements[i].historique and
          all(np.array_equal(a.placements[i].resultats_mc[k], b.placements[i].resultats_mc[k]) for k in a.placements[i].resultats_mc) for i in range(3)))

# ---------- T11 : débordement (conservation de l'argent) ; chaîne A -> B -> C
rng = np.random.default_rng(3)
mk = lambda nom, ci, v, pl, deb: Placement(nom=nom, capital_initial=ci, versement_mensuel=v, taux_moyen=0.0, plafond=pl, debordement=deb)
A_, B_, C_ = mk("A", 1000, 100, 2000, "B"), mk("B", 500, 5, 1500, "C"), mk("C", 0, 10, None, None)
n, ans = 4000, 6
dem = {"A": np.maximum(rng.normal(100, 80, (n, ans)), 0), "B": np.maximum(rng.normal(5, 3, (n, ans)), 0), "C": np.maximum(rng.normal(10, 5, (n, ans)), 0)}
eff, exc = simulation.repartir_versements([C_, B_, A_], dem, ans)           # ordre de liste volontairement inversé
tot_dem = sum(np.repeat(d, 12, axis=1).sum(axis=1) for d in dem.values())
tot_eff = eff["A"].sum(1) + eff["B"].sum(1) + eff["C"].sum(1)
check("T11a conservation : versements acceptés (A+B+C) = versements demandés (rien n'est perdu)", np.allclose(tot_dem, tot_eff))
cumA = 1000 + eff["A"].sum(1); cumB = 500 + eff["B"].sum(1)
check("T11b plafonds respectés (A <= 2000, B <= 1500)", cumA.max() <= 2000 + 1e-9 and cumB.max() <= 1500 + 1e-9)
ownB = np.repeat(dem["B"], 12, axis=1).sum(1); ownC = np.repeat(dem["C"], 12, axis=1).sum(1)
check("T11c B reçoit l'excédent de A (il accepte plus que ses propres demandes)", np.mean(eff["B"].sum(1) > ownB + 1e-9) > 0.95)
check("T11c' C reçoit en cascade l'excédent de B (chaîne A -> B -> C)", np.mean(eff["C"].sum(1) > ownC + 1e-9) > 0.95)
check("T11d excédent de A = ce qui est refusé par A", np.allclose(exc["A"].sum(1), np.repeat(dem["A"], 12, axis=1).sum(1) - eff["A"].sum(1)))

# sans débordement : l'argent est perdu pour la simulation et signalé
A2 = mk("A", 1000, 100, 2000, None)
eff2, exc2 = simulation.repartir_versements([A2], {"A": dem["A"]}, ans)
check("T11e sans débordement : excédent signalé, non réinjecté", exc2["A"].sum() > 0)

# ---------- T12 : erreurs de configuration
check("T12a cycle de débordements détecté", raises(ValueError, lambda: simulation.repartir_versements(
    [mk("A", 0, 1, 10, "B"), mk("B", 0, 1, 10, "A")], {"A": np.ones((1, 1)), "B": np.ones((1, 1))}, 1)))
check("T12b cible de débordement inconnue", raises(ValueError, lambda: simulation.repartir_versements(
    [mk("A", 0, 1, 10, "Z")], {"A": np.ones((1, 1))}, 1)))
check("T12c debordement sans plafond refusé", raises(ValueError, lambda: Placement(nom="A", capital_initial=0, versement_mensuel=1, taux_moyen=0.0, debordement="B")))
check("T12d poches + taux_moyen refusé", raises(ValueError, lambda: Placement(nom="A", capital_initial=0, versement_mensuel=1, taux_moyen=0.01, poches=[Poche("a", 1, 0.01)])))
check("T12e poches + volatilite refusé", raises(ValueError, lambda: Placement(nom="A", capital_initial=0, versement_mensuel=1, volatilite=0.1, poches=[Poche("a", 1, 0.01)])))
check("T12f poches + scenarios refusé", raises(ValueError, lambda: Placement(nom="A", capital_initial=0, versement_mensuel=1, scenarios={"x": 0.1}, poches=[Poche("a", 1, 0.01)])))
check("T12g noms de poches dupliqués refusé", raises(ValueError, lambda: Placement(nom="A", capital_initial=0, versement_mensuel=1, poches=[Poche("a", 1, 0.01), Poche("a", 1, 0.02)])))
check("T12h matrice de corrélation incohérente refusée", raises(ValueError, lambda: Placement(nom="A", capital_initial=0, versement_mensuel=1, poches=[Poche("a", 1, 0.01), Poche("b", 1, 0.02), Poche("c", 1, 0.02)],
                                                                    correlation_poches=[[1, .9, -.9], [.9, 1, .9], [-.9, .9, 1]])))
check("T12i poche lognormale refusée", raises(ValueError, lambda: Placement(nom="A", capital_initial=0, versement_mensuel=1, poches=[Poche("a", 1, 0.01, 0.1, "lognormale")])))
check("T12j sans taux_moyen ni poches refusé", raises(ValueError, lambda: Placement(nom="A", capital_initial=0, versement_mensuel=1)))
pf_dup = Portefeuille(); pf_dup.ajouter_placement(Placement(nom="A", capital_initial=0, versement_mensuel=1, taux_moyen=0.0))
check("T12k nom de placement dupliqué refusé", raises(ValueError, lambda: pf_dup.ajouter_placement(Placement(nom="A", capital_initial=0, versement_mensuel=1, taux_moyen=0.0))))
check("T12l corrélation scalaire acceptée (poches 3)", Placement(nom="A", capital_initial=0, versement_mensuel=1, poches=[Poche("a", 1, 0.01, .1), Poche("b", 1, 0.02, .1), Poche("c", 1, .03, .1)], correlation_poches=0.5).matrice_correlation()[0, 1] == 0.5)

# ---------- T13 : scénarios
pfs = Portefeuille(inflation_moyenne=0.02, inflation_volatilite=0.01, ps_global=0.186)
pea = Placement(nom="PEA", capital_initial=9000, versement_mensuel=800, versement_incertitude=200, taux_moyen=0.035, volatilite=0.15,
                loi_rendement="student", frais=0.006, taux_ps=0.186, scenarios={"pessimiste": 0.015, "central": 0.035, "optimiste": 0.055})
liv = Placement(nom="LA", capital_initial=6000, versement_mensuel=100, taux_moyen=0.015, taux_ps=0.0)
pfs.ajouter_placement(pea); pfs.ajouter_placement(liv)
res = pfs.projeter_scenarios(8, 3000, rng=np.random.default_rng(11))
caps = {n: r.resultats_mc["capital_reel"][:, -1].mean() for n, r in res.items()}
check("T13a trois scénarios, rendement monotone", list(res) == ["pessimiste", "central", "optimiste"] and caps["pessimiste"] < caps["central"] < caps["optimiste"])
check("T13b placements originaux non modifiés", pea.taux_moyen == 0.035 and pea.scenarios and pea.resultats_mc is None and pea.historique == [])
check("T13c le livret (sans scénario) garde ses résultats identiques d'un scénario à l'autre",
      all(np.array_equal(res["pessimiste"].placements[1].resultats_mc["capital_reel"], res[n].placements[1].resultats_mc["capital_reel"]) for n in res))
pe = Placement(nom="PEA", capital_initial=9000, versement_mensuel=800, versement_incertitude=200, taux_moyen=0.03, volatilite=0.15, loi_rendement="student", taux_ps=0.186,
               scenarios={"a": 0.03, "b": 0.03})
pf2 = Portefeuille(inflation_moyenne=0.02, inflation_volatilite=0.01); pf2.ajouter_placement(pe)
r2 = pf2.projeter_scenarios(5, 2000, rng=np.random.default_rng(1))
check("T13d même hasard dans chaque scénario (deux scénarios de même taux -> résultats identiques)",
      np.array_equal(r2["a"].resultats_mc["capital_reel"], r2["b"].resultats_mc["capital_reel"]))
d1 = pfs.projeter_scenarios(8, 1000, rng=np.random.default_rng(7)); d2 = pfs.projeter_scenarios(8, 1000, rng=np.random.default_rng(7))
check("T13e reproductible à seed fixe", all(np.array_equal(d1[n].resultats_mc["capital_reel"], d2[n].resultats_mc["capital_reel"]) for n in d1))
check("T13f sans scénario défini -> erreur claire", raises(ValueError, lambda: Portefeuille().projeter_scenarios(5, 10)))
# écart entre scénarios en espérance ≈ écart analytique pour un placement à rendement déterministe
pd = Placement(nom="D", capital_initial=1000, versement_mensuel=0, taux_moyen=0.02, taux_ps=0.0, scenarios={"bas": 0.01, "haut": 0.03})
pfd = Portefeuille(inflation_moyenne=0.0); pfd.ajouter_placement(pd)
rd = pfd.projeter_scenarios(10, 10, rng=np.random.default_rng(0))
check("T13g valeurs analytiques (1000*1.01^10 et 1000*1.03^10)", approx(rd["bas"].placements[0].resultats_mc["capital_nominal"][0, -1], 1000 * 1.01 ** 10, 1e-9) and approx(rd["haut"].placements[0].resultats_mc["capital_nominal"][0, -1], 1000 * 1.03 ** 10, 1e-9))

# ---------- T14 : débordement bout en bout (déterministe + MC)
def pf_debord(deb):
    pf = Portefeuille(inflation_moyenne=0.0, inflation_volatilite=0.0, ps_global=0.0)
    pf.ajouter_placement(Placement(nom="LA", capital_initial=900, versement_mensuel=100, taux_moyen=0.0, taux_ps=0.0, plafond=1000, debordement=deb))
    pf.ajouter_placement(Placement(nom="LDDS", capital_initial=0, versement_mensuel=0, taux_moyen=0.0, taux_ps=0.0, plafond=12000))
    pf.projeter_deterministe(1); pf.projeter_monte_carlo(1, 20, rng=np.random.default_rng(0))
    return pf
avec, sans = pf_debord("LDDS"), pf_debord(None)
check("T14a avec débordement : LA=1000, LDDS=1100 (patrimoine 2100 conservé)", approx(avec.capital_total(), 2100) and approx(avec.placements[1].historique[-1]["capital_nominal"], 1100))
check("T14b sans débordement : patrimoine 1000, excédent 1100 signalé", approx(sans.capital_total(), 1000) and approx(sans.rapport_plafonds()[0]["excedent_deterministe"], 1100))
check("T14c idem en Monte-Carlo", approx(avec.resultats_mc["capital_nominal"][0, -1], 2100) and approx(sans.resultats_mc["capital_nominal"][0, -1], 1000))
rap = sans.rapport_plafonds()
check("T14d rapport_plafonds : proba d'atteindre le plafond = 100 %", approx(rap[0]["proba_plafond_atteint"], 1.0))

# ---------- T15 : gain en pouvoir d'achat (versements déflatés à leur date)
# a) sans inflation : gain_reel == gain_nominal == ancienne définition
p0 = Placement(nom="Z", capital_initial=1000, versement_mensuel=100, taux_moyen=0.04, taux_ps=0.172)
h = det(p0, 8, infl=0.0)[-1]
check("T15a inflation 0 : gain_reel == gain_nominal == gain_nominal_deflate",
      approx(h["gain_reel"], h["gain_nominal"]) and approx(h["gain_nominal_deflate"], h["gain_nominal"]))
# b) 1000 euros à 0 % pendant 8 ans à 2 % d'inflation : 1000/1,02^8 - 1000 = -146,6
pz = Placement(nom="Z0", capital_initial=1000, versement_mensuel=0, taux_moyen=0.0, ps=False)
hz = det(pz, 8, infl=0.02)[-1]
check("T15b 1000 EUR à 0 % sur 8 ans à 2 % : gain_reel = 1000/1,02^8 - 1000",
      approx(hz["gain_reel"], 1000 / 1.02 ** 8 - 1000) and approx(hz["gain_nominal_deflate"], 0.0))
# c) un seul versement mensuel de 120 (12 mois, taux 0) : déflaté à chaque mois
pm = Placement(nom="Zm", capital_initial=0, versement_mensuel=120, taux_moyen=0.0, ps=False)
hm = det(pm, 1, infl=0.02)[-1]
verse_attendu = sum(120 / 1.02 ** (m / 12) for m in range(1, 13))
check("T15c versements mensuels déflatés à leur mois (interpolation géométrique)",
      approx(hm["verse_reel"], verse_attendu) and approx(hm["gain_reel"], 1440 / 1.02 - verse_attendu))
# d) un placement qui rapporte moins que l'inflation a un gain réel négatif
pl = Placement(nom="Liv", capital_initial=1000, versement_mensuel=50, taux_moyen=0.015, ps=False)
check("T15d rendement 1,5 % < inflation 2 % : gain_reel < 0 alors que le gain nominal est > 0",
      det(pl, 8, infl=0.02)[-1]["gain_reel"] < 0 < det(pl, 8, infl=0.02)[-1]["gain_nominal"])
# e) le PS reste calculé sur le gain NOMINAL : gain_reel = (gain_nominal + versé)/F - versé réel
hh = det(p0, 8, infl=0.02)[-1]
total_verse = 1000 + 96 * 100
check("T15e PS sur gain nominal puis déflation : formule du gain_reel",
      approx(hh["gain_reel"], (hh["gain_nominal"] + total_verse) / 1.02 ** 8 - hh["verse_reel"]))
# f) Monte-Carlo sans aléa (inflation constante) == déterministe, y compris pour gain_reel (T8 couvre l'AV)
pfm = Portefeuille(inflation_moyenne=0.02, inflation_volatilite=0.0, ps_global=0.186)
pfm.ajouter_placement(Placement(nom="M", capital_initial=2000, versement_mensuel=150, taux_moyen=0.03, volatilite=0.0))
pfm.projeter_deterministe(6); pfm.projeter_monte_carlo(6, 10, rng=np.random.default_rng(1))
check("T15f MC sans aléa == déterministe (gain_reel et gain_nominal_deflate)",
      all(approx(pfm.resultats_mc["gain_reel"][0, i], pfm.placements[0].historique[i]["gain_reel"])
          and approx(pfm.resultats_mc["gain_nominal_deflate"][0, i], pfm.placements[0].historique[i]["gain_nominal_deflate"])
          for i in range(6)))
# g) inflation aléatoire : l'inflation cumulée de fin d'année est cohérente (capital et versements, 1 versement initial)
pfa = Portefeuille(inflation_moyenne=0.02, inflation_volatilite=0.01, ps_global=0.0)
pfa.ajouter_placement(Placement(nom="Q", capital_initial=1000, versement_mensuel=0, taux_moyen=0.0, volatilite=0.0, ps=False))
pfa.projeter_monte_carlo(5, 200, rng=np.random.default_rng(2))
cap_reel = pfa.resultats_mc["capital_reel"]   # = 1000 / F
check("T15g MC inflation aléatoire : gain_reel = capital_reel - 1000 (capital seul versé)",
      np.allclose(pfa.resultats_mc["gain_reel"], cap_reel - 1000, rtol=0, atol=1e-8))

# ---------- T16 : témoin « compte à 0 % » (tous les versements programmés, sans rendement)
# a) un placement à 0 %, sans PS ni frais, retombe exactement sur le témoin (déterministe)
p00 = Placement(nom="P0", capital_initial=2000, versement_mensuel=150, taux_moyen=0.0, ps=False)
h00 = det(p00, 8, infl=0.02)
check("T16a placement à 0 % == témoin (capital nominal, capital réel, gain en pouvoir d'achat)",
      all(approx(h["capital_nominal"], h["temoin_capital_nominal"]) and approx(h["capital_reel"], h["temoin_capital_reel"])
          and approx(h["gain_reel"], h["temoin_gain_reel"]) for h in h00))
# b) sans inflation, le témoin ne perd rien
hs = det(p00, 8, infl=0.0)
check("T16b inflation 0 : gain du témoin = 0 et capital réel = versé cumulé",
      all(approx(h["temoin_gain_reel"], 0.0) for h in hs) and approx(hs[-1]["temoin_capital_reel"], 2000 + 96 * 150))
# c) 1000 EUR seuls, 8 ans, 2 % : -146,6 (même chiffre que le post)
hzt = det(Placement(nom="T1000", capital_initial=1000, versement_mensuel=0, taux_moyen=0.04), 8, infl=0.02)[-1]
check("T16c 1000 EUR à 0 % : gain du témoin = 1000/1,02^8 - 1000, quel que soit le rendement du placement",
      approx(hzt["temoin_gain_reel"], 1000 / 1.02 ** 8 - 1000) and approx(hzt["temoin_capital_nominal"], 1000))
# d) versements mensuels : formule explicite du gain du témoin
hm2 = det(Placement(nom="TM", capital_initial=500, versement_mensuel=120, taux_moyen=0.03), 3, infl=0.025)[-1]
verse_prevu_reel = 500 + sum(120 / 1.025 ** (m / 12) for m in range(1, 37))
check("T16d témoin avec versements : (versé nominal)/F - versements déflatés à leur mois",
      approx(hm2["temoin_gain_reel"], (500 + 36 * 120) / 1.025 ** 3 - verse_prevu_reel))
# e) plafond atteint : le témoin garde TOUT l'argent programmé, le placement seulement ce qui est accepté
pp = Placement(nom="PL", capital_initial=900, versement_mensuel=100, taux_moyen=0.0, ps=False, plafond=1000)
hp = det(pp, 1, infl=0.0)[-1]
check("T16e plafond 1000 atteint : capital placement 1000, témoin 900 + 12*100 = 2100",
      approx(hp["capital_nominal"], 1000) and approx(hp["temoin_capital_nominal"], 2100))
# f) Monte-Carlo sans aléa == déterministe pour le témoin
check("T16f MC sans aléa == déterministe (témoin, 3 clés)",
      all(approx(pfm.resultats_mc[c][0, i], pfm.placements[0].historique[i][c])
          for c in ("temoin_capital_nominal", "temoin_capital_reel", "temoin_gain_reel") for i in range(6)))
# g) inflation et versements aléatoires : un placement à 0 % == témoin, simulation par simulation
pfz = Portefeuille(inflation_moyenne=0.02, inflation_volatilite=0.01, ps_global=0.0)
pfz.ajouter_placement(Placement(nom="Z", capital_initial=3000, versement_mensuel=200, versement_incertitude=80,
                                taux_moyen=0.0, volatilite=0.0, ps=False))
pfz.projeter_monte_carlo(5, 300, rng=np.random.default_rng(3))
r = pfz.resultats_mc
check("T16g MC aléatoire : placement à 0 % == témoin, simulation par simulation",
      all(np.allclose(r[a], r[b], rtol=0, atol=1e-8) for a, b in [("capital_nominal", "temoin_capital_nominal"),
          ("capital_reel", "temoin_capital_reel"), ("gain_reel", "temoin_gain_reel")]))
# h) le témoin utilise les versements demandés : avec plafond atteint en MC, il dépasse le capital nominal
pfp = Portefeuille(inflation_moyenne=0.0, inflation_volatilite=0.0, ps_global=0.0)
pfp.ajouter_placement(Placement(nom="PL", capital_initial=900, versement_mensuel=100, taux_moyen=0.0, volatilite=0.0, ps=False, plafond=1000))
pfp.projeter_monte_carlo(1, 5, rng=np.random.default_rng(4))
check("T16h MC avec plafond : témoin = 2100, placement = 1000",
      approx(pfp.resultats_mc["temoin_capital_nominal"][0, -1], 2100) and approx(pfp.resultats_mc["capital_nominal"][0, -1], 1000))
# i) agrégats du Portefeuille : somme des placements, statistiques de risque
pfs = Portefeuille(inflation_moyenne=0.02, inflation_volatilite=0.01, ps_global=0.186)
pfs.ajouter_placement(Placement(nom="A", capital_initial=1000, versement_mensuel=100, taux_moyen=0.04, volatilite=0.1))
pfs.ajouter_placement(Placement(nom="B", capital_initial=500, versement_mensuel=50, taux_moyen=0.01))
pfs.projeter_deterministe(4); pfs.projeter_monte_carlo(4, 400, rng=np.random.default_rng(5))
st = pfs.statistiques_risque()
check("T16i portefeuille : témoin = somme des placements ; stats cohérentes",
      approx(pfs.temoin_capital_total(), sum(p.historique[-1]["temoin_capital_reel"] for p in pfs.placements))
      and approx(pfs.temoin_gain_total(), sum(p.historique[-1]["temoin_gain_reel"] for p in pfs.placements))
      and approx(st["temoin_gain_moyen"], pfs.resultats_mc["temoin_gain_reel"][:, -1].mean())
      and 0.0 <= st["proba_sous_temoin"] <= 1.0 and st["temoin_gain_moyen"] < 0)

print("\nTOUS LES TESTS PASSENT" if ok_all else "\nECHECS PRÉSENTS")
