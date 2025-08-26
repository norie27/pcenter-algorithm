#!/usr/bin/env python3
"""
Test du PBS Stratifié avec optimisations + CSV Logging
"""

import os
import sys
import time
import argparse
import csv
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from src.utils.read_instance import read_capacitated_instance_complete
    from src.algorithms.pbs_strat import run_stratified_pbs
    from src.algorithms.localsearchstrat import StratifiedLocalSearch
    from src.algorithms.construction import ConstructionIntelligente, construction_intelligente_optimized
    print("✅ Imports OK (version optimisée)")
except ImportError as e:
    print(f"❌ Erreur d'import: {e}")
    sys.exit(1)

class PBSLogger:
    """Logger CSV pour PBS avec suivi détaillé"""
    
    def __init__(self, instance_name: str, num_nodes: int, num_centers: int, output_dir: str = "logs"):
        self.instance_name = instance_name
        self.num_nodes = num_nodes
        self.num_centers = num_centers
        self.output_dir = output_dir
        
        # Créer le dossier de logs
        os.makedirs(output_dir, exist_ok=True)
        
        # Noms des fichiers CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.population_file = os.path.join(output_dir, f"population_{instance_name}_{timestamp}.csv")
        self.generations_file = os.path.join(output_dir, f"generations_{instance_name}_{timestamp}.csv")
        self.improvements_file = os.path.join(output_dir, f"improvements_{instance_name}_{timestamp}.csv")
        
        # Headers CSV
        self.init_csv_files()
        
        print(f"📝 Logging activé pour {instance_name} (n={num_nodes}, p={num_centers}):")
        print(f"   Population: {self.population_file}")
        print(f"   Générations: {self.generations_file}")
        print(f"   Améliorations: {self.improvements_file}")
    
    def init_csv_files(self):
        """Initialise les fichiers CSV avec headers"""
        
        # Fichier population
        with open(self.population_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Instance_Name', 'Num_Nodes', 'Num_Centers', 'Generation', 'Solution_ID', 
                'Solution', 'Cost', 'Rank', 'Type', 'Timestamp'
            ])
        
        # Fichier générations
        with open(self.generations_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Instance_Name', 'Num_Nodes', 'Num_Centers', 'Generation', 'Best_Cost', 
                'Worst_Cost', 'Avg_Cost', 'Population_Size', 'New_Solutions', 'Improvements', 
                'Time_Gen', 'Total_Time', 'Timestamp'
            ])
        
        # Fichier améliorations
        with open(self.improvements_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Generation', 'Parent_Cost', 'Child_Cost', 'Improvement', 'Operator', 
                'Parent_Solution', 'Child_Solution', 'Timestamp'
            ])
    
    def log_population(self, generation: int, population: list, pop_type: str = "standard"):
        """Log l'état complet de la population"""
        timestamp = datetime.now().isoformat()
        
        with open(self.population_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Trier par coût pour avoir le rang
            population_sorted = sorted(population, key=lambda x: x[1])
            
            for rank, (solution, cost) in enumerate(population_sorted):
                writer.writerow([
                    self.instance_name,
                    self.num_nodes,
                    self.num_centers,
                    generation, 
                    f"sol_{rank+1}",
                    str(solution),
                    f"{cost:.6f}",
                    rank + 1,
                    pop_type,
                    timestamp
                ])
    
    def log_generation(self, generation: int, population: list, new_solutions: int, 
                      improvements: int, gen_time: float, total_time: float):
        """Log les stats d'une génération"""
        costs = [cost for _, cost in population if cost != float('inf')]
        
        if costs:
            best_cost = min(costs)
            worst_cost = max(costs)
            avg_cost = sum(costs) / len(costs)
        else:
            best_cost = worst_cost = avg_cost = float('inf')
        
        timestamp = datetime.now().isoformat()
        
        with open(self.generations_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                self.instance_name, self.num_nodes, self.num_centers,
                generation, f"{best_cost:.6f}", f"{worst_cost:.6f}", f"{avg_cost:.6f}",
                len(population), new_solutions, improvements, f"{gen_time:.3f}", 
                f"{total_time:.3f}", timestamp
            ])
    
    def log_improvement(self, generation: int, parent_cost: float, child_cost: float,
                       operator: str, parent_solution: list, child_solution: list):
        """Log une amélioration spécifique"""
        improvement = parent_cost - child_cost
        timestamp = datetime.now().isoformat()
        
        with open(self.improvements_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                generation, f"{parent_cost:.6f}", f"{child_cost:.6f}", 
                f"{improvement:.6f}", operator, str(parent_solution), 
                str(child_solution), timestamp
            ])


def test_pbs_simple_optimized_with_logging(filename: str):
    """Test simple du PBS avec logging CSV complet"""
    print("=" * 70)
    print(" TEST PBS STRATIFIÉ OPTIMISÉ AVEC LOGGING CSV")
    print("=" * 70)
    
    # Extraire nom instance
    instance_name = os.path.splitext(os.path.basename(filename))[0]
    
    # Charger l'instance
    print(f"📁 Chargement instance: {filename}")
    instance_data = read_capacitated_instance_complete(filename)
    
    if instance_data is None:
        print("❌ Échec chargement instance")
        return False
    
    print(f"✅ Instance chargée: n={instance_data['n']}, p={instance_data['p']}, strates={instance_data['nbS']}")
    
    # Initialiser le logger
    logger = PBSLogger(instance_name, instance_data['n'], instance_data['p'])
    
    print()
    print("🚀 Lancement PBS avec logging détaillé...")
    start_time = time.time()
    
    # Lancer PBS avec logging
    best_solution, best_cost = run_stratified_pbs_with_logging(
        instance_data=instance_data,
        max_generations=5,
        ls_verbose=False,
        use_parallel=False,
        n_processes=8,
        logger=logger  # Passer le logger
    )
    
    total_time = time.time() - start_time
    
    # Résultats finaux
    print("=" * 70)
    print(" RÉSULTATS AVEC LOGGING")
    print("=" * 70)
    
    if best_cost != float('inf'):
        print(f"✅ PBS terminé avec succès!")
        print(f"   Meilleure solution: {best_solution}")
        print(f"   Coût final: {best_cost:.6f}")
        print(f"   Temps total: {total_time:.2f}s")
        
        print(f"\n📊 FICHIERS GÉNÉRÉS:")
        print(f"   📋 Population: {logger.population_file}")
        print(f"   📈 Générations: {logger.generations_file}")  
        print(f"   🎯 Améliorations: {logger.improvements_file}")
        
        # Résumé des logs
        try:
            # Compter les lignes dans chaque fichier
            with open(logger.population_file, 'r') as f:
                pop_lines = len(f.readlines()) - 1  # -1 pour header
            
            with open(logger.generations_file, 'r') as f:
                gen_lines = len(f.readlines()) - 1
            
            with open(logger.improvements_file, 'r') as f:
                imp_lines = len(f.readlines()) - 1
            
            print(f"\n📊 STATISTIQUES LOGGING:")
            print(f"   Solutions loggées: {pop_lines}")
            print(f"   Générations loggées: {gen_lines}")
            print(f"   Améliorations loggées: {imp_lines}")
            
        except Exception as e:
            print(f"   ⚠️ Erreur lecture stats: {e}")
        
        return True
    else:
        print(f"❌ PBS a échoué (coût infini)")
        return False


def run_stratified_pbs_with_logging(
    instance_data,
    target_cost=None,
    max_generations=2,
    ls_verbose=False,
    use_parallel=False,
    n_processes=None,
    logger=None
):
    """Version de PBS avec logging intégré"""
    print("🔧 Utilisation PBS avec logging intégré")
    
    try:
        from src.algorithms.pbs_strat import StratifiedPBSAlgorithm
        
        # Créer l'algorithme PBS avec logging
        pbs = StratifiedPBSAlgorithmWithLogging(
            instance_data, 
            ls_verbose=ls_verbose,
            use_parallel=use_parallel,
            n_processes=n_processes,
            logger=logger
        )
        
        return pbs.run(target_cost, max_generations)
        
    except ImportError as e:
        print(f"❌ Erreur d'import PBS: {e}")
        return run_stratified_pbs(
            instance_data=instance_data,
            target_cost=target_cost,
            max_generations=max_generations,
            ls_verbose=ls_verbose,
            use_parallel=use_parallel,
            n_processes=n_processes
        )


class StratifiedPBSAlgorithmWithLogging:
    """Version modifiée du PBS avec logging intégré"""
    
    def __init__(self, instance_data, ls_verbose=False, use_parallel=False, 
                 n_processes=None, logger=None):
        # Import et initialisation standard
        from src.algorithms.pbs_strat import StratifiedPBSAlgorithm
        
        # Créer l'algorithme de base
        self.pbs = StratifiedPBSAlgorithm(
            instance_data, ls_verbose, use_parallel, n_processes
        )
        
        self.logger = logger
        self.start_time = time.time()
        
    def run(self, target_cost=None, max_generations=1):
        """Version run avec logging"""
        
        # PHASE 1: INITIALISATION AVEC LOGGING
        print("[PBS-LOGGING] Initialisation avec logging...")
        init_start = time.time()
        
        # Utiliser l'initialisation standard du PBS
        if self.pbs.use_parallel:
            self.pbs.initialize_population_parallel()
        else:
            self.pbs.initialize_population()
        
        init_time = time.time() - init_start
        
        if len(self.pbs.P) == 0:
            print("[PBS-LOGGING] ❌ Aucune solution initiale générée")
            return [], float('inf')
        
        # Logger la population initiale
        if self.logger:
            print("📝 Logging population initiale...")
            self.logger.log_population(0, self.pbs.P, "initial")
            self.logger.log_generation(0, self.pbs.P, len(self.pbs.P), 0, init_time, init_time)
        
        # PHASE 2: GÉNÉRATIONS AVEC LOGGING
        generations_start = time.time()
        
        while self.pbs.generation < max_generations:
            if target_cost is not None and self.pbs.P[0][1] <= target_cost:
                print(f"[PBS-LOGGING] 🎯 Objectif atteint: {self.pbs.P[0][1]:.2f} ≤ {target_cost}")
                break
            
            gen_start_time = time.time()
            initial_population_size = len(self.pbs.P)
            
            print(f"[PBS-LOGGING] Génération {self.pbs.generation+1} avec logging...")
            
            # Sauvegarder la population avant génération
            old_population = self.pbs.P.copy()
            
            # Effectuer la génération standard
            if self.pbs.use_parallel:
                self.pbs.perform_generation_parallel()
            else:
                self.pbs.perform_generation_selective_vnd(top_k_vnd=60)
            
            gen_time = time.time() - gen_start_time
            total_time = time.time() - self.start_time
            
            # Calculer les améliorations
            new_solutions = len(self.pbs.P) - initial_population_size
            if new_solutions < 0:
                new_solutions = 0  # Population peut diminuer si doublons supprimés
            
            improvements = self.count_improvements(old_population, self.pbs.P)
            
            # Logger la génération
            if self.logger:
                print(f"📝 Logging génération {self.pbs.generation}...")
                self.logger.log_population(self.pbs.generation, self.pbs.P, "generation")
                self.logger.log_generation(
                    self.pbs.generation, self.pbs.P, new_solutions, 
                    improvements, gen_time, total_time
                )
                
                # Logger les améliorations spécifiques
                self.log_specific_improvements(old_population, self.pbs.P)
        
        # Résultats finaux
        total_time = time.time() - self.start_time
        best_solution, best_cost = self.pbs.P[0]
        
        print(f"[PBS-LOGGING] === RÉSUMÉ FINAL AVEC LOGS ===")
        print(f"   Générations: {self.pbs.generation}")
        print(f"   Temps total: {total_time:.2f}s")
        print(f"   Meilleure solution: {best_solution}")
        print(f"   Meilleur coût: {best_cost:.6f}")
        print(f"   ====================================\n")
        
        return best_solution, best_cost
    
    def count_improvements(self, old_pop, new_pop):
        """Compte le nombre d'améliorations"""
        old_best = old_pop[0][1] if old_pop else float('inf')
        new_best = new_pop[0][1] if new_pop else float('inf')
        
        return 1 if new_best < old_best else 0
    
    def log_specific_improvements(self, old_pop, new_pop):
        """Log les améliorations spécifiques détectées"""
        if not self.logger:
            return
        
        old_costs = {tuple(sol): cost for sol, cost in old_pop}
        
        for solution, cost in new_pop:
            sol_tuple = tuple(solution)
            if sol_tuple not in old_costs:
                # Nouvelle solution - chercher la "meilleure parent"
                if old_pop:
                    best_parent_cost = min(c for _, c in old_pop)
                    if cost < best_parent_cost:
                        # C'est une amélioration
                        best_parent = min(old_pop, key=lambda x: x[1])
                        self.logger.log_improvement(
                            self.pbs.generation, best_parent[1], cost, 
                            "genetic", best_parent[0], solution
                        )


# Modification du main pour inclure le logging
def main():
    parser = argparse.ArgumentParser(description="Test PBS Stratifié Optimisé avec CSV Logging")
    parser.add_argument("instance_file", help="Fichier d'instance")
    parser.add_argument("--simple", action="store_true", help="Test PBS simple avec stats optimisations + CSV")
    parser.add_argument("--construction", action="store_true", help="Test construction optimisée")
    parser.add_argument("--vnd", action="store_true", help="Test recherche locale optimisée")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark performance complet")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.instance_file):
        print(f"❌ Fichier non trouvé: {args.instance_file}")
        return 1
    
    success = True
    
    if args.construction:
        success = test_construction_optimized(args.instance_file)
    elif args.vnd:
        success = test_recherche_locale_optimized(args.instance_file)
    elif args.benchmark:
        success = test_performance_complet(args.instance_file)
    else:  # --simple ou pas d'option (AVEC LOGGING)
        success = test_pbs_simple_optimized_with_logging(args.instance_file)
    
    print("=" * 70)
    if success:
        print("🎉 TESTS RÉUSSIS!")
        if not (args.construction or args.vnd or args.benchmark):
            print("📊 Fichiers CSV générés dans le dossier 'logs/'")
        print("💡 Options disponibles:")
        print("   --simple     : PBS avec stats + CSV logging")
        print("   --construction : Test construction seule")
        print("   --vnd        : Test recherche locale seule") 
        print("   --benchmark  : Benchmark complet 5 cycles")
    else:
        print("❌ TESTS ÉCHOUÉS")
    print("=" * 70)
    
    return 0 if success else 1


# Réutiliser les autres fonctions de test du fichier original
def test_construction_optimized(filename: str):
    """Test spécifique de la construction optimisée (fonction originale)"""
    # [Garder votre fonction originale ici]
    pass

def test_recherche_locale_optimized(filename: str):
    """Test spécifique de la recherche locale optimisée (fonction originale)"""
    # [Garder votre fonction originale ici]
    pass

def test_performance_complet(filename: str):
    """Test de performance complet (fonction originale)"""
    # [Garder votre fonction originale ici]
    pass


if __name__ == "__main__":
    sys.exit(main())