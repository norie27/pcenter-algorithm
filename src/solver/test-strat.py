print(" Démarrage du test de la recherche locale...")

import os
import sys
import argparse
import time
import random
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from src.utils.read_instance import read_capacitated_instance_complete
    from src.algorithms.localsearchstrat import StratifiedLocalSearch
    print("✅ Imports OK")
except ImportError as e:
    print(f" Erreur d'import: {e}")
    sys.exit(1)


def test_vnd_intelligent(filename: str, nb_constructions: int = 10):
    """Test VND Intelligent avec affichage simplifié"""
    print(f" Test VND Intelligent sur {nb_constructions} constructions")
    print("=" * 60)
    
    # Charger l'instance
    instance_data = read_capacitated_instance_complete(filename)
    if instance_data is None:
        print("❌ Échec de la lecture du fichier")
        return False
    
    ls = StratifiedLocalSearch(instance_data, verbose=False)
    
    solutions = []
    
    for i in range(nb_constructions):
        print(f"\n🔄 Test {i+1}/{nb_constructions}")
        
        # Construction + VND Intelligent
        solution_initiale = ls.intelligent_construction()
        result_initial = ls.evaluate_solution(solution_initiale)
        
        if result_initial['feasible']:
            cout_initial = result_initial['objective_value']
            print(f"   AVANT VND: {solution_initiale} → {cout_initial:.1f}")
            
            # VND Intelligent
            solution_finale, cout_final = ls.recherche_locale_vnd_intelligent(solution_initiale)
            
            # Calcul amélioration
            amelioration = ((cout_initial - cout_final) / cout_initial) * 100 if cout_initial > 0 else 0
            
            print(f"   APRÈS VND: {solution_finale} → {cout_final:.1f} ({amelioration:+.1f}%)")
            
            solutions.append({
                'initial': (solution_initiale, cout_initial),
                'final': (solution_finale, cout_final),
                'amelioration': amelioration
            })
        else:
            print(f"   ❌ Construction non faisable")
    
    # Résultats finaux
    if solutions:
        print(f"\n📊 RÉSULTATS VND INTELLIGENT:")
        print(f"   • Tests réussis: {len(solutions)}/{nb_constructions}")
        
        ameliorations = [s['amelioration'] for s in solutions]
        couts_finaux = [s['final'][1] for s in solutions]
        
        print(f"   • Amélioration moyenne: {sum(ameliorations)/len(ameliorations):.1f}%")
        print(f"   • Coût final moyen: {sum(couts_finaux)/len(couts_finaux):.1f}")
        
        ameliorations_positives = [a for a in ameliorations if a > 0]
        print(f"   • Solutions améliorées: {len(ameliorations_positives)}/{len(solutions)}")
        
        if ameliorations_positives:
            print(f"   • Meilleure amélioration: {max(ameliorations_positives):.1f}%")
        
        print(f"\n  SOLUTIONS:")
        solutions_triees = sorted(solutions, key=lambda x: x['final'][1])
        for i, sol in enumerate(solutions_triees[:10]):
            sol_init, cout_init = sol['initial']
            sol_final, cout_final = sol['final']
            print(f"   {i+1}. {sol_init} → {sol_final} (coût: {cout_init:.1f} → {cout_final:.1f})")
    
    print("=" * 60)
    return len(solutions) > 0


def test_vnd_intelligent_detaille(filename: str):
    """Test VND Intelligent détaillé sur UNE solution"""
    print(f"🔍 Test VND Intelligent détaillé")
    print("=" * 50)
    
    # Charger l'instance
    instance_data = read_capacitated_instance_complete(filename)
    if instance_data is None:
        print("❌ Échec de la lecture du fichier")
        return False
    
    ls = StratifiedLocalSearch(instance_data, verbose=False)  # verbose=True pour détails
    
    # Génération d'une solution
    solution = ls.intelligent_construction()
    result = ls.evaluate_solution(solution)
    
    if not result['feasible']:
        print("❌ Solution initiale non faisable")
        return False
    
    cout_initial = result['objective_value']
    print(f"\n✅ SOLUTION GÉNÉRÉE: {solution} → Coût: {cout_initial:.1f}")
    
    # VND Intelligent détaillé
    print(f"\n" + "="*50)
    print(f" VND INTELLIGENT DÉTAILLÉ")
    print(f"="*50)
    
    solution_finale, cout_final = ls.recherche_locale_vnd_intelligent(solution)
    
    # Bilan
    amelioration = ((cout_initial - cout_final) / cout_initial) * 100 if cout_initial > 0 else 0
    
    print(f"\n" + "="*50)
    print(f"BILAN FINAL")
    print(f"="*50)
    print(f"   AVANT VND:    {solution} → {cout_initial:.1f}")
    print(f"   APRÈS VND:    {solution_finale} → {cout_final:.1f}")
    print(f"   AMÉLIORATION: {amelioration:+.1f}%")
    
    if solution != solution_finale:
        print(f"   MOUVEMENTS:")
        for i in range(len(solution)):
            if solution[i] != solution_finale[i]:
                print(f"     Centre {i}: {solution[i]} → {solution_finale[i]}")
    else:
        print(f"   STATUS: Solution déjà optimale")
    
    return True


def test_construction_intelligente(filename: str):
    """Test de la construction intelligente seule avec évaluation"""
    print(f" Test de construction intelligente: {filename}")
    print("=" * 60)
    
    # Charger l'instance
    instance_data = read_capacitated_instance_complete(filename)
    if instance_data is None:
        print("❌ Échec de la lecture du fichier")
        return False
    
    print(f"📊 Instance chargée: n={instance_data['n']}, p={instance_data['p']}, strates={instance_data['nbS']}")
    
    # Créer l'objet de recherche locale
    ls = StratifiedLocalSearch(instance_data, verbose=False)
    
    print("\n Construction intelligente:")
    start_time = time.time()
    intelligent_solution = ls.intelligent_construction()
    intelligent_time = time.time() - start_time
    print(f"   Solution générée: {intelligent_solution}")
    print(f"   Temps de construction: {intelligent_time:.3f}s")
    
    print("\n Évaluation avec Gurobi:")
    start_eval = time.time()
    intelligent_result = ls.evaluate_solution(intelligent_solution)
    intelligent_eval_time = time.time() - start_eval
    
    print(f"\n Résultat:")
    print(f"   Coût: {intelligent_result['objective_value']:.2f}")
    print(f"   Faisable: {intelligent_result['feasible']}")
    print(f"   Temps d'évaluation: {intelligent_eval_time:.3f}s")
    
    if intelligent_result['feasible']:
        print(f"    Construction intelligente réussie !")
    else:
        print(f"   ❌ Solution non faisable")
    
    print("=" * 60)
    return intelligent_result['feasible']


def main():
    parser = argparse.ArgumentParser(
        description="Test Construction Intelligente + VND Intelligent"
    )
    parser.add_argument("instance_file", help="Chemin vers le fichier d'instance")
    
    # Options
    parser.add_argument("--construction-only", action="store_true",
                       help="Test construction intelligente seule")
    parser.add_argument("--vnd-intelligent", type=int, default=0,
                       help="Test VND Intelligent sur N constructions")
    parser.add_argument("--vnd-detail", action="store_true",
                       help="Test VND Intelligent détaillé sur une solution")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print(" TEST CONSTRUCTION + VND INTELLIGENT")
    print("=" * 60)
    
    success = True
    
    if args.construction_only:
        success = test_construction_intelligente(args.instance_file)
    elif args.vnd_intelligent > 0:
        success = test_vnd_intelligent(args.instance_file, args.vnd_intelligent)
    elif args.vnd_detail:
        success = test_vnd_intelligent_detaille(args.instance_file)
    else:
        # Mode par défaut : test simple sur 5 solutions
        success = test_vnd_intelligent(args.instance_file, 5)
    
    # Résumé final
    print("\n" + "=" * 60)
    if success:
        print("  TESTS  TERMINÉS  !")
        print("✅ Tous les tests ont réussi")
    else:
        print("❌ TESTS ÉCHOUÉS")
    print("=" * 60)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())