# test_debug_pbs_operateurs.py
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.utils.read_instance import read_capacitated_instance_complete
from src.algorithms.pbs_strat import StratifiedPBSAlgorithm

filename = "data/instancesSurcharges/alpha0_2/pmed/pmed1_1.txt"
instance_data = read_capacitated_instance_complete(filename)

# Créer un objet PBS pour tester SES opérateurs
pbs = StratifiedPBSAlgorithm(instance_data, ls_verbose=False)

# Solutions tests
solution1 = [21, 22, 64, 38, 34]
solution2 = [93, 76, 22, 41, 6]

print(f"🔍 TEST DES OPÉRATEURS PBS CORRIGÉS")
print(f"n={instance_data['n']}, p={instance_data['p']}")
print("-" * 50)

# TEST M1_stratified (devrait être OK)
print("TEST M1_stratified:")
for i in range(3):
    result = pbs.M1_stratified(solution1)
    print(f"  {solution1} → {result} (taille: {len(result)})")

# TEST M2_stratified (DOIT être corrigé)
print("\nTEST M2_stratified:")
for i in range(3):
    result = pbs.M2_stratified(solution1)
    print(f"  {solution1} → {result} (taille: {len(result)})")

# TEST X1_stratified
print("\nTEST X1_stratified:")
for i in range(3):
    result = pbs.X1_stratified(solution1, solution2)
    print(f"  Parents → {result} (taille: {len(result)})")

# TEST X2_stratified (DOIT être corrigé)
print("\nTEST X2_stratified:")
for i in range(3):
    r1, r2 = pbs.X2_stratified(solution1, solution2)
    print(f"  Parents → {r1} (taille: {len(r1)}), {r2} (taille: {len(r2)})")