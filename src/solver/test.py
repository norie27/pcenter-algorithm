

import os
import sys
import numpy as np
import time


sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.utils.read_instance import lectureInstances


try:
    from src.solver.solve import solve
    print(f"✅ Import solve OK: {type(solve)}")
except ImportError as e:
    print(f"❌ Erreur import depuis src.solver: {e}")
    
    # Alternative : import du module puis récupérer la fonction
    try:
        import src.solver.solve as solve_module
        solve = solve_module.solve
        print(f"✅ Import via module OK: {type(solve)}")
    except ImportError as e2:
        print(f"❌ Erreur import module: {e2}")
        sys.exit(1)

def test_solver_complet(filename: str):
    """Test complet du solver d'Antonin"""
    print(f"🔍 Test avec fichier: {filename}")
    print("=" * 50)
    
    # Étape 1: Charger instance
    print("📖 Chargement de l'instance...")
    result = lectureInstances(filename)
    
    if result is None:
        print("❌ Échec du chargement")
        return False
    
    nnodes, p, nbS, maxDist, distances, capacity, demand, stratum, stratumCenter, alpha = result
    print(f"✅ Instance: n={nnodes}, p={p}, strates={nbS}")
    
    # Étape 2: Préparer données
    print("📦 Préparation des données pour Antonin...")
    instance_data = {
        'distances': distances,
        'num_nodes': nnodes,
        'num_centers': p,
        'demands': demand,
        'capacities': capacity,
        'alpha': alpha,
        'stratum': stratum,
        'stratum_center': stratumCenter,
        'fonction': 'B',
        'num_strata': nbS
    }
    print("✅ Données préparées")
    
    # Étape 3: Appeler solver
    print("🔄 Appel du solver...")
    start_time = time.time()
    
    try:
        solution = solve(instance_data, model_class='stratified')
        solve_time = time.time() - start_time
        
        print(f"✅ Solver terminé en {solve_time:.2f}s")
        
        # NOUVEAU : Afficher les assignations détaillées
        print("\n📊 RÉSULTAT DÉTAILLÉ:")
        print(f"   • Coût objectif: {solution.get('objective_value', 'N/A')}")
        print(f"   • Status: {solution.get('gurobi_status', 'N/A')}")
        print(f"   • Centres: {solution.get('centers', [])}")
        
        if 'primary_assignments' in solution:
            print(f"\n📍 ASSIGNATIONS PRINCIPALES:")
            for (s, i), j in list(solution['primary_assignments'].items())[:5]:  # 5 premiers
                print(f"     (strate_{s}, nœud_{i}) → centre_{j}")
            if len(solution['primary_assignments']) > 5:
                print(f"     ... et {len(solution['primary_assignments']) - 5} autres")
            
        if 'backup_assignments' in solution:
            print(f"\n🆘 ASSIGNATIONS SECOURS:")
            for (s, i), j in list(solution['backup_assignments'].items())[:5]:  # 5 premiers
                print(f"     (strate_{s}, nœud_{i}) → centre_{j}")
            if len(solution['backup_assignments']) > 5:
                print(f"     ... et {len(solution['backup_assignments']) - 5} autres")
        
        return True
        
    except Exception as e:
        print(f"❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()
        return False

# Test
if __name__ == "__main__":
    fichier_test = "data/instancesSurcharges/alpha0_1/Aleatoire/alea20_2_1.txt"
    test_solver_complet(fichier_test)