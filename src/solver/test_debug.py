# test_debug.py
from src.utils.read_instance import read_capacitated_instance_complete
from src.algorithms.localsearchstrat import StratifiedLocalSearch

# 1. Charger votre instance de 500 nœuds
filename = "data/instancesSurcharges/alpha0_2/Pmed/pmed21_3.txt"  # Remplacez par le vrai nom
instance_data = read_capacitated_instance_complete(filename)

print(f"Instance chargée: n={instance_data['n']}, p={instance_data['p']}")

# 2. Créer une solution manuelle très simple
solution_simple = []
for i in range(instance_data['n']):
    if len(solution_simple) < instance_data['p']:
        if instance_data['stratumCenter'][i][0] == 1:  # Centre valide
            solution_simple.append(i)

print(f"Solution simple créée: {solution_simple}")
print(f"Nombre de centres: {len(solution_simple)}")

# 3. Tester cette solution avec Gurobi
ls = StratifiedLocalSearch(instance_data, verbose=True)
result = ls.evaluate_solution(solution_simple)

print(f"Résultat Gurobi:")
print(f"  - Faisable: {result['feasible']}")
print(f"  - Coût: {result.get('objective_value', 'N/A')}")