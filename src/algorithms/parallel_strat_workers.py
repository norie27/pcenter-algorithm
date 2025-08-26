# parallel_strat_workers.py - VERSION FIXÉE
import numpy as np
import random
import time
import os
from typing import List, Tuple, Dict
from multiprocessing import Pool, cpu_count

# Variables globales pour les workers
_global_instance_data = None

def init_stratified_worker(instance_data, seed):
    """Initialise chaque worker avec les données stratifiées"""
    global _global_instance_data
    
    _global_instance_data = instance_data
    
    # Seed unique pour chaque worker
    random.seed(seed)
    np.random.seed(seed)

def apply_vnd_worker(solution):
    """VND dans worker - SANS import de localsearchstrat"""
    global _global_instance_data
    
    try:
        # Import LOCAL dans le worker (évite import circulaire)
        import sys
        import os
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        
        # Import direct évitant les dépendances circulaires
        from src.algorithms.localsearchstrat import StratifiedLocalSearch
        
        # Créer instance LOCALE dans le worker
        ls = StratifiedLocalSearch(_global_instance_data, verbose=False)
        ls.evaluation_cache = {}  # Cache vide pour éviter problèmes sérialisation
        
        # Appeler votre VND avec moins d'itérations pour PBS
        return ls.recherche_locale_vnd_intelligent(solution)
        
    except Exception as e:
        print(f"[WORKER] Erreur VND: {e}")
        # Fallback: retourner la solution sans amélioration
        return solution, 999999.0

def process_stratified_pair_worker(args):
    """Version simplifiée du traitement de paire"""
    i, j, Pi, Pj, n, p = args
    
    global _global_instance_data
    
    results = []
    
    try:
        # Import LOCAL des opérateurs (évite problèmes dépendances)
        from src.algorithms.genetic_operators import M1_global, M2_global, X1_global, X2_global
        
        # M1(Pj) + VND
        m1_child = M1_global(Pj, n, p)
        # Validation rapide
        if len(m1_child) == p:
            m1_improved, m1_cost = apply_vnd_worker(m1_child)
            results.append((m1_improved, m1_cost))
        
        # M2(Pi) + VND  
        m2_child = M2_global(Pi, _global_instance_data['distances'])
        if len(m2_child) == p:
            m2_improved, m2_cost = apply_vnd_worker(m2_child)
            results.append((m2_improved, m2_cost))
        
        # X1(Pi, Pj) + VND
        x1_child = X1_global(Pi, Pj, n, p)
        if len(x1_child) == p:
            x1_improved, x1_cost = apply_vnd_worker(x1_child)
            results.append((x1_improved, x1_cost))
        
        # X2(Pi, Pj) + VND (seulement premier enfant pour éviter surcharge)
        x2_child1, x2_child2 = X2_global(Pi, Pj, n, p, _global_instance_data['distances'])
        
        if len(x2_child1) == p:
            x2_improved1, x2_cost1 = apply_vnd_worker(x2_child1)
            results.append((x2_improved1, x2_cost1))
        
    except Exception as e:
        print(f"[WORKER] Erreur traitement paire {i}-{j}: {e}")
        return []
    
    return results

def pbs_init_worker(args):
    """Initialisation simplifiée d'une solution"""
    worker_id, instance_data = args
    
    global _global_instance_data
    
    # Seed unique
    # Seed plus simple et sûr
    seed = (int(time.time()) + os.getpid() + worker_id) % (2**32 - 1)
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        # Import LOCAL de la construction
        from src.algorithms.construction import ConstructionIntelligente
        
        construction_data = {
            'distances': instance_data['distances'],
            'num_nodes': instance_data['n'],
            'num_centers': instance_data['p'],
            'capacities': instance_data['capacity'],
            'stratum_center': instance_data['stratumCenter'],
            'num_strata': 1
        }
        
        constructor = ConstructionIntelligente(construction_data)
        solution = constructor.construire(alpha=0.5, verbose=False)
        
        # VND sur la solution construite
        final_solution, final_cost = apply_vnd_worker(solution)
        
        return final_solution, final_cost
        
    except Exception as e:
        print(f"[INIT_WORKER] Erreur worker {worker_id}: {e}")
        return None, float('inf')

# MODIFICATION 3: Dans votre pbs_strat.py
# Modifier ces méthodes pour utiliser les workers fixés

def perform_generation_parallel(self):
    """Version fixée de la génération parallèle"""
    print(f"[PBS-STRATIFIED] Génération {self.generation+1} (parallèle)")
    gen_start_time = time.time()
    
    improvements = 0
    total_pairs = 0
    
    if len(self.P) > 1:
        # Préparer les arguments pour les workers
        pairs_args = []
        for i, (Pi, Pi_cost) in enumerate(self.P):
            for j, (Pj, Pj_cost) in enumerate(self.P):
                if i != j:
                    pairs_args.append((i, j, Pi, Pj, self.n, self.p))
        
        total_pairs = len(pairs_args)
        
        if pairs_args:
            try:
                # Import du worker fixé
                from .parallel_strat_workers import init_stratified_worker, process_stratified_pair_worker
                
                with Pool(processes=self.n_processes, 
                         initializer=init_stratified_worker, 
                         initargs=(self.instance_data, int(time.time()) + self.generation)) as pool:
                    
                    # Traitement par petits batches pour éviter surcharge
                    batch_size = min(4, len(pairs_args))
                    for i in range(0, len(pairs_args), batch_size):
                        batch = pairs_args[i:i+batch_size]
                        batch_results = pool.map(process_stratified_pair_worker, batch)
                        
                        # Traiter les résultats du batch
                        for pair_results in batch_results:
                            for child, cost in pair_results:
                                if cost != float('inf') and self.update_population(child, cost):
                                    improvements += 1
                        
                        print(f"   Batch {i//batch_size + 1}: {len(batch)} paires traitées")
            
            except Exception as e:
                print(f"[PBS] Erreur parallélisme: {e}")
                print("[PBS] Fallback vers mode séquentiel")
                # Fallback vers votre méthode séquentielle
                return self.perform_generation()
    
    self.generation += 1
    gen_time = time.time() - gen_start_time
    
    print(f"[PBS-STRATIFIED] Gen {self.generation}: {total_pairs} paires, "
          f"{improvements} améliorations, meilleur = {self.P[0][1]:.2f} "
          f"(temps: {gen_time:.2f}s)\n")

def initialize_population_parallel(self):
    """Version fixée de l'initialisation parallèle"""
    print(f"[PBS-STRATIFIED] Initialisation population parallèle...")
    init_start = time.time()
    
    try:
        from .parallel_strat_workers import init_stratified_worker, pbs_init_worker
        
        with Pool(processes=self.n_processes, 
                 initializer=init_stratified_worker, 
                 initargs=(self.instance_data, int(time.time()))) as pool:
            
            # Générer plus de solutions que nécessaire
            args_list = [(i, self.instance_data) for i in range(self.population_size * 2)]
            results = pool.map(pbs_init_worker, args_list)
            
            # Filtrer et trier les résultats
            valid_results = [(sol, cost) for sol, cost in results if cost != float('inf')]
            valid_results.sort(key=lambda x: x[1])
            
            # Prendre les meilleures
            for solution, cost in valid_results[:self.population_size]:
                if self.update_population(solution, cost):
                    print(f"   ✅ Solution {len(self.P)}: coût {cost:.2f}")
    
    except Exception as e:
        print(f"[PBS] Erreur initialisation parallèle: {e}")
        print("[PBS] Fallback vers initialisation séquentielle")
        return self.initialize_population()
    
    self.P.sort(key=lambda x: x[1])
    
    init_time = time.time() - init_start
    print(f"[PBS-STRATIFIED] Initialisation terminée en {init_time:.2f}s")
    print(f"   Population: {len(self.P)} solutions, meilleur = {self.P[0][1]:.2f}\n")