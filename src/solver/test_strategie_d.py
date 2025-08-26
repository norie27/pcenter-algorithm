#!/usr/bin/env python3
"""
Test simple pour déboguer la Stratégie D - Destruction biaisée progressive
"""

import os
import sys
import time

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from src.utils.read_instance import read_capacitated_instance_complete
    from src.algorithms.localsearchstrat import StratifiedLocalSearch
    from src.algorithms.construction import ConstructionIntelligente
    print("✅ Imports OK")
except ImportError as e:
    print(f"❌ Erreur d'import: {e}")
    sys.exit(1)


def test_strategie_d_simple(filename: str):
    """Test ciblé de la Stratégie D uniquement"""
    print("=" * 70)
    print(" 🎯 TEST STRATÉGIE D - DESTRUCTION BIAISÉE PROGRESSIVE")
    print("=" * 70)
    
    # 1. Charger l'instance
    print(f"📁 Chargement instance: {filename}")
    instance_data = read_capacitated_instance_complete(filename)
    
    if instance_data is None:
        print("❌ Échec chargement instance")
        return False
    
    print(f"✅ Instance chargée: n={instance_data['n']}, p={instance_data['p']}")
    
    # 2. Générer une solution initiale
    print(f"\n🏗️ Génération solution initiale...")
    construction_data = {
        'distances': instance_data['distances'],
        'num_nodes': instance_data['n'],
        'num_centers': instance_data['p'],
        'capacities': instance_data['capacity'],
        'stratum_center': instance_data['stratumCenter'],
        'num_strata': 1
    }
    
    constructor = ConstructionIntelligente(construction_data)
    solution_initiale = constructor.construire(alpha=0.5, verbose=False)
    
    print(f"   Solution initiale: {solution_initiale}")
    print(f"   Nombre de centres: {len(solution_initiale)}")
    
    # 3. Créer l'objet de recherche locale
    print(f"\n🔍 Initialisation recherche locale...")
    ls = StratifiedLocalSearch(instance_data, verbose=True)  # Mode verbeux pour voir les détails
    
    # 4. Évaluer la solution initiale
    print(f"\n📊 Évaluation solution initiale...")
    result_initial = ls.evaluate_solution(solution_initiale)
    
    if not result_initial['feasible']:
        print("❌ Solution initiale non faisable!")
        return False
    
    cout_initial = result_initial['objective_value']
    unmapped_w = result_initial['backup_assignments']
    
    print(f"   Coût initial: {cout_initial:.2f}")
    print(f"   Solution faisable: ✅")
    
    # 5. TESTER LA STRATÉGIE D DIRECTEMENT
    print(f"\n🎯 TEST STRATÉGIE D PROGRESSIVE:")
    print("=" * 50)
    
    try:
        # Appeler directement la stratégie D
        start_time = time.time()
        
        nouvelle_solution, nouveau_cout, amelioration = ls.strategy_destruction_reconstruction_dispersion(
        solution_initiale, cout_initial, unmapped_w
        )
        
        strat_time = time.time() - start_time
        
        print(f"\n📊 RÉSULTATS STRATÉGIE D:")
        print(f"   Temps d'exécution: {strat_time:.3f}s")
        print(f"   Solution originale: {solution_initiale}")
        print(f"   Solution finale: {nouvelle_solution}")
        print(f"   Coût original: {cout_initial:.2f}")
        print(f"   Coût final: {nouveau_cout:.2f}")
        
        if amelioration:
            improvement = cout_initial - nouveau_cout
            improvement_pct = (improvement / cout_initial) * 100
            print(f"   ✅ AMÉLIORATION TROUVÉE!")
            print(f"   📈 Gain: {improvement:.2f} ({improvement_pct:.1f}%)")
        else:
            print(f"   ❌ Aucune amélioration trouvée")
        
        # Vérifier la solution
        if len(nouvelle_solution) == len(solution_initiale):
            print(f"   ✅ Nombre de centres correct: {len(nouvelle_solution)}")
        else:
            print(f"   ❌ Erreur nombre centres: {len(nouvelle_solution)} ≠ {len(solution_initiale)}")
        
        if len(set(nouvelle_solution)) == len(nouvelle_solution):
            print(f"   ✅ Pas de doublons")
        else:
            print(f"   ❌ Doublons détectés!")
        
        return True
        
    except Exception as e:
        print(f"❌ ERREUR lors du test Stratégie D:")
        print(f"   Exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_fonctions_nocivite(filename: str):
    """Test spécifique des fonctions de nocivité pure"""
    print("=" * 70)
    print(" 🧪 TEST FONCTIONS NOCIVITÉ PURE")
    print("=" * 70)
    
    instance_data = read_capacitated_instance_complete(filename)
    if instance_data is None:
        return False
    
    print(f"Instance: n={instance_data['n']}, p={instance_data['p']}")
    
    # Générer solution test
    construction_data = {
        'distances': instance_data['distances'],
        'num_nodes': instance_data['n'],
        'num_centers': instance_data['p'],
        'capacities': instance_data['capacity'],
        'stratum_center': instance_data['stratumCenter'],
        'num_strata': 1
    }
    
    constructor = ConstructionIntelligente(construction_data)
    solution_test = constructor.construire(alpha=0.5, verbose=False)
    
    print(f"Solution test: {solution_test}")
    
    # Créer objet LS et évaluer
    ls = StratifiedLocalSearch(instance_data, verbose=False)
    result = ls.evaluate_solution(solution_test)
    
    if not result['feasible']:
        print("❌ Solution test non faisable")
        return False
    
    unmapped_w = result['backup_assignments']
    cout = result['objective_value']
    
    print(f"Coût solution: {cout:.2f}")
    
    # TEST DES FONCTIONS NOCIVITÉ
    print(f"\n🔬 Test calcul nocivités pures:")
    
    try:
        # Tester la fonction de calcul de nocivités
        nocivites = ls.calculer_nocivites_pures_avec_donnees_existantes(solution_test, unmapped_w)
        
        print(f"   Nocivités calculées: {len(nocivites)} centres")
        
        for centre, nocivite in nocivites.items():
            print(f"      Centre {centre}: nocivité = {nocivite:.3f}")
        
        # Identifier le centre le plus nocif
        centre_max_nocif = max(nocivites.keys(), key=lambda x: nocivites[x])
        nocivite_max = nocivites[centre_max_nocif]
        
        print(f"\n   🎯 Centre le plus nocif: {centre_max_nocif} (nocivité = {nocivite_max:.3f})")
        
        # Tester sélection biaisée pour 1 centre
        print(f"\n🎲 Test sélection biaisée (1 centre):")
        centres_supprimes = ls.selection_biaisee_destruction_progressive(solution_test, 1, unmapped_w)
        print(f"   Centre sélectionné: {centres_supprimes}")
        
        # Tester pour 2 centres
        print(f"\n🎲 Test sélection biaisée (2 centres):")
        centres_supprimes_2 = ls.selection_biaisee_destruction_progressive(solution_test, 2, unmapped_w)
        print(f"   Centres sélectionnés: {centres_supprimes_2}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur test nocivités: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_repositioning_complet(filename: str):
    """Test du repositioning intelligent complet avec la nouvelle Stratégie D"""
    print("=" * 70)
    print(" 🔄 TEST REPOSITIONING INTELLIGENT COMPLET")
    print("=" * 70)
    
    instance_data = read_capacitated_instance_complete(filename)
    if instance_data is None:
        return False
    
    print(f"Instance: n={instance_data['n']}, p={instance_data['p']}")
    
    # Solution initiale
    construction_data = {
        'distances': instance_data['distances'],
        'num_nodes': instance_data['n'],
        'num_centers': instance_data['p'],
        'capacities': instance_data['capacity'],
        'stratum_center': instance_data['stratumCenter'],
        'num_strata': 1
    }
    
    constructor = ConstructionIntelligente(construction_data)
    solution_initiale = constructor.construire(alpha=0.5, verbose=False)
    
    print(f"Solution initiale: {solution_initiale}")
    
    # Test repositioning
    ls = StratifiedLocalSearch(instance_data, verbose=True)
    result_initial = ls.evaluate_solution(solution_initiale)
    
    if not result_initial['feasible']:
        print("❌ Solution non faisable")
        return False
    
    cout_initial = result_initial['objective_value']
    print(f"Coût initial: {cout_initial:.2f}")
    
    print(f"\n🔄 LANCEMENT REPOSITIONING INTELLIGENT:")
    print("=" * 50)
    
    try:
        start_time = time.time()
        
        nouvelle_solution, nouveau_cout, amelioration = ls.repositioning_intelligent(
            solution_initiale, cout_initial
        )
        
        repo_time = time.time() - start_time
        
        print(f"\n📊 RÉSULTATS REPOSITIONING:")
        print(f"   Temps total: {repo_time:.3f}s")
        print(f"   Solution originale: {solution_initiale}")
        print(f"   Solution finale: {nouvelle_solution}")
        print(f"   Coût: {cout_initial:.2f} → {nouveau_cout:.2f}")
        
        if amelioration:
            improvement = cout_initial - nouveau_cout
            print(f"   ✅ AMÉLIORATION: {improvement:.2f}")
        else:
            print(f"   ❌ Aucune amélioration")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur repositioning: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_strategie_d.py <instance_file> [--nocivite|--repo]")
        print("  --nocivite : Tester seulement les fonctions de nocivité")
        print("  --repo     : Tester le repositioning complet")
        return 1
    
    filename = sys.argv[1]
    
    if not os.path.exists(filename):
        print(f"❌ Fichier non trouvé: {filename}")
        return 1
    
    success = True
    
    if "--nocivite" in sys.argv:
        success = test_fonctions_nocivite(filename)
    elif "--repo" in sys.argv:
        success = test_repositioning_complet(filename)
    else:
        success = test_strategie_d_simple(filename)
    
    print("=" * 70)
    if success:
        print("🎉 TEST RÉUSSI!")
    else:
        print("❌ TEST ÉCHOUÉ")
    print("=" * 70)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())