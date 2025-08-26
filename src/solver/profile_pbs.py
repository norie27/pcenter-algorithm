#!/usr/bin/env python3
"""
Script de profiling pour identifier les parties les plus coûteuses de l'algorithme PBS
Usage: python profile_pbs.py votre_instance.txt
"""

import cProfile
import pstats
import io
import sys
import os
import time
from pstats import SortKey

def profile_pbs_algorithm(instance_file):
    """
    Profile votre algorithme PBS et génère un rapport détaillé
    """
    print(f"🔍 Profiling de l'algorithme PBS sur {instance_file}")
    print("=" * 70)
    
    # Créer le profiler
    pr = cProfile.Profile()
    
    # Mesurer le temps total
    start_time = time.time()
    
    # Démarrer le profiling
    pr.enable()
    
    try:
        # Importer et exécuter votre algorithme selon votre structure
        sys.path.append('src')
        sys.path.append('.')
        
        # OPTION 1: Utiliser votre test_pbs_simple_optimized
        try:
            from src.solver.main_pbs import test_pbs_simple_optimized
            print("📊 Exécution de test_pbs_simple_optimized...")
            success = test_pbs_simple_optimized(instance_file)
            print(f"✅ Algorithme terminé, succès: {success}")
        except ImportError:
            print("❌ Impossible d'importer main_pbs, essai méthode directe...")
            
            # OPTION 2: Utiliser votre structure PBS directement
            try:
                from src.utils.read_instance import read_capacitated_instance_complete
                from src.algorithms.pbs_strat import run_stratified_pbs
                
                print("📊 Chargement instance et exécution PBS directe...")
                
                # Charger l'instance avec votre fonction
                instance_data = read_capacitated_instance_complete(instance_file)
                
                if instance_data is None:
                    print("❌ Échec chargement instance")
                    return
                    
                print(f"✅ Instance chargée: n={instance_data['n']}, p={instance_data['p']}")
                
                # Exécuter PBS avec vos paramètres
                best_solution, best_cost = run_stratified_pbs(
                    instance_data=instance_data,
                    max_generations=1,
                    ls_verbose=False,
                    use_parallel=False
                )
                
                print(f"✅ PBS terminé: coût final = {best_cost:.2f}")
                
            except ImportError as e:
                print(f"❌ Erreur d'import: {e}")
                print("❌ Veuillez adapter les imports selon votre structure")
                return
                
    except Exception as e:
        print(f"❌ Erreur pendant l'exécution: {e}")
        return
    finally:
        # Arrêter le profiling
        pr.disable()
    
    total_time = time.time() - start_time
    print(f"⏱️  Temps total mesuré: {total_time:.2f}s")
    
    # Analyser les résultats
    analyze_profiling_results(pr)

def analyze_profiling_results(pr):
    """
    Analyse les résultats du profiling et génère des rapports
    """
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s)
    
    print("\n" + "=" * 70)
    print("🎯 ANALYSE DES GOULOTS D'ÉTRANGLEMENT")
    print("=" * 70)
    
    # 1. TOP 15 fonctions par temps cumulé (plus important)
    print("\n🔴 TOP 15 - TEMPS CUMULÉ (incluant sous-fonctions)")
    print("-" * 70)
    ps.sort_stats(SortKey.CUMULATIVE).print_stats(15)
    
    # 2. TOP 15 fonctions par temps propre
    print("\n🟡 TOP 15 - TEMPS PROPRE (fonction seule)")
    print("-" * 70)
    ps.sort_stats(SortKey.TIME).print_stats(15)
    
    # 3. Fonctions les plus appelées
    print("\n🔵 TOP 15 - PLUS APPELÉES")
    print("-" * 70)
    ps.sort_stats(SortKey.CALLS).print_stats(15)
    
    # 4. Fonctions les plus lentes par appel - VERSION CORRIGÉE
    print("\n🟠 TOP 15 - PLUS LENTES PAR APPEL")
    print("-" * 70)
    print("Rang  Appels   Temps Tot.  Temps/Appel  Fonction")
    print("-" * 70)
    
    # Accéder aux stats correctement
    stats_dict = ps.stats  # Utiliser .stats au lieu de .get_stats()
    stats_with_percall = []
    
    for func, stat in stats_dict.items():
        if stat[0] > 0:  # stat[0] = nombre d'appels
            time_per_call = stat[2] / stat[0]  # stat[2] = temps total / nombre d'appels
            stats_with_percall.append((func, stat, time_per_call))
    
    # Trier par temps par appel décroissant
    stats_with_percall.sort(key=lambda x: x[2], reverse=True)
    
    # Afficher les 15 premiers
    for i, (func, stat, time_per_call) in enumerate(stats_with_percall[:15]):
        func_name = f"{func[0]}:{func[1]}({func[2]})"
        calls = stat[0]
        total_time = stat[2]
        print(f"{i+1:2d}   {calls:8d}   {total_time:8.3f}   {time_per_call:8.6f}  {func_name}")
    
    # Sauvegarder les résultats
    ps.dump_stats('pbs_profiling.prof')
    
    print("\n" + "=" * 70)
    print("💾 SAUVEGARDE")
    print("=" * 70)
    print("✅ Profil complet sauvé: pbs_profiling.prof")
    print("✅ Pour analyse détaillée:")
    print("   python -m pstats pbs_profiling.prof")
    
    # Résumé des insights
    print_insights(ps)

def print_insights(ps):
    """
    Génère des insights automatiques sur les performances
    """
    print("\n" + "=" * 70)
    print("🧠 INSIGHTS AUTOMATIQUES")
    print("=" * 70)
    
    # Obtenir les stats correctement
    stats_dict = ps.stats  # Utiliser .stats au lieu de .get_stats()
    
    # Analyser les fonctions avec le plus de temps cumulé
    sorted_by_cumtime = sorted(stats_dict.items(), key=lambda x: x[1][3], reverse=True)  # stat[3] = temps cumulé
    
    print("🎯 RECOMMANDATIONS D'OPTIMISATION:")
    
    total_time = sorted_by_cumtime[0][1][3] if sorted_by_cumtime else 0  # temps cumulé total
    
    for i, (func, stat) in enumerate(sorted_by_cumtime[:8]):  # Top 8
        percentage = (stat[3] / total_time * 100) if total_time > 0 else 0  # stat[3] = temps cumulé
        func_name = f"{func[0]}:{func[1]}({func[2]})"
        
        print(f"   {i+1}. {func_name}")
        print(f"      ⏱️  {stat[3]:.2f}s ({percentage:.1f}% du total)")  # stat[3] = temps cumulé
        print(f"      📞 {stat[0]} appels")  # stat[0] = nombre d'appels
        if stat[0] > 0:
            print(f"      📊 {stat[3]/stat[0]:.4f}s par appel")
        
        # Suggestions spécifiques à votre code
        if 'gurobi' in func_name.lower() or 'optimize' in func_name.lower():
            print("      💡 GOULOT: Appels Gurobi - Optimiser le cache d'évaluation")
        elif 'evaluate_solution' in func_name.lower():
            print("      💡 GOULOT: Évaluations - Améliorer le cache ou réduire les appels")
        elif 'vnd' in func_name.lower() or 'recherche_locale' in func_name.lower():
            print("      💡 OPTIMISATION: VND - Réduire les itérations ou stratégies")
        elif 'construction' in func_name.lower():
            print("      💡 OPTIMISATION: Construction - Utiliser cache ou calculs batch")
        elif 'repositioning' in func_name.lower():
            print("      💡 OPTIMISATION: Repositioning - Optimiser stratégies intelligentes")
        elif 'pbs' in func_name.lower() or 'generation' in func_name.lower():
            print("      💡 OPTIMISATION: PBS - Réduire population ou générations")
        elif 'copy' in func_name.lower():
            print("      💡 OPTIMISATION: Éviter les copies inutiles de listes")
        elif 'numba' in func_name.lower():
            print("      💡 INFO: Code Numba (déjà optimisé)")
        elif 'distances' in func_name.lower():
            print("      💡 OPTIMISATION: Calculs distances - Pré-calculer ou cache")
        else:
            print("      💡 ANALYSE: Fonction à examiner pour optimisations")
        
        print()
    
    # Analyse spécifique aux patterns de votre code
    print("🔍 ANALYSE SPÉCIFIQUE À VOTRE CODE:")
    
    # Détecter les problèmes courants
    gurobi_time = 0
    vnd_time = 0
    construction_time = 0
    
    for func, stat in sorted_by_cumtime:
        func_name = f"{func[0]}:{func[1]}({func[2]})".lower()
        
        if 'gurobi' in func_name or 'optimize' in func_name:
            gurobi_time += stat[3]  # temps cumulé
        elif 'vnd' in func_name or 'recherche_locale' in func_name:
            vnd_time += stat[3]
        elif 'construction' in func_name:
            construction_time += stat[3]
    
    if gurobi_time > total_time * 0.6:  # Plus de 60% du temps
        print("   🚨 PROBLÈME MAJEUR: Gurobi prend trop de temps!")
        print("      → Augmenter drastiquement l'efficacité du cache")
        print("      → Réduire TimeLimit Gurobi à 20ms")
        print("      → Vérifier que le cache fonctionne bien")
        
    elif vnd_time > total_time * 0.4:  # Plus de 40% du temps
        print("   ⚠️  VND coûteux:")
        print("      → Réduire max_iterations VND à 2")
        print("      → Optimiser les stratégies de repositioning")
        print("      → Limiter les tests de candidats")
        
    elif construction_time > total_time * 0.3:  # Plus de 30% du temps
        print("   ⚠️  Construction lente:")
        print("      → Utiliser calculs batch Numba")
        print("      → Réduire la taille du RCL")
        
    else:
        print("   ✅ Répartition du temps relativement équilibrée")
        print("      → Optimisations générales recommandées")

def main():
    """
    Point d'entrée principal
    """
    if len(sys.argv) != 2:
        print("Usage: python profile_pbs.py <instance_file>")
        print("Exemple: python profile_pbs.py data/instancesSurcharges/alpha0_2/Pmed/pmed6_1.txt")
        print()
        print("🎯 Ce script va identifier automatiquement les goulots d'étranglement dans votre PBS!")
        print("📊 Recherche spécifiquement:")
        print("   • Temps Gurobi (évaluations)")
        print("   • Temps VND (recherche locale)")
        print("   • Temps construction")
        print("   • Temps repositioning")
        print("   • Efficacité des caches")
        return
    
    instance_file = sys.argv[1]
    
    if not os.path.exists(instance_file):
        print(f"❌ Fichier non trouvé: {instance_file}")
        print("💡 Exemples de fichiers à utiliser:")
        print("   data/instancesSurcharges/alpha0_2/Pmed/pmed6_1.txt")
        print("   instances/votre_instance.txt")
        return
    
    print(f"🎯 PROFILING DE VOTRE ALGORITHME PBS")
    print(f"📁 Instance: {instance_file}")
    print(f"⏱️  Mesure automatique des temps d'exécution...")
    print()
    
    profile_pbs_algorithm(instance_file)

if __name__ == "__main__":
    main()