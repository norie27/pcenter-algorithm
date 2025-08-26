import numpy as np
import random
import time
from typing import List, Tuple, Optional, Dict
from multiprocessing import Pool, cpu_count
import os

# Imports pour la recherche locale stratifiée
from .localsearchstrat import StratifiedLocalSearch
from .genetic_operators import M1_global, M2_global, X1_global, X2_global
from src.algorithms.construction import construire_rcl_optimized, selection_biaisee_optimized,ConstructionIntelligente
# NOUVEAUX IMPORTS POUR LE PARALLÉLISME
from .parallel_strat_workers import (
    init_stratified_worker, 
    process_stratified_pair_worker,
    pbs_init_worker 
)

class StratifiedPBSAlgorithm:
    """PBS adapté pour le problème stratifié avec centres de secours"""

    def __init__(
        self,
        instance_data: Dict,
        ls_verbose: bool = False,
        use_parallel: bool = True,  # NOUVEAU PARAMÈTRE
        n_processes: Optional[int] = None  # NOUVEAU PARAMÈTRE
    ):
        
        
        
        # Données d'instance (INCHANGÉ)
        self.instance_data = instance_data
        self.n = instance_data['n']
        self.p = instance_data['p']
        self.distances = instance_data['distances']
        self.ls_verbose = ls_verbose
        
        # NOUVEAUX PARAMÈTRES PARALLÉLISME
        self.use_parallel = use_parallel   # Auto-désactiver pour petites instances
        self.n_processes = n_processes if n_processes else min(cpu_count(), 8)
        
        # Paramètres PBS (INCHANGÉ)
        self.population_size = 10
        self.P: List[Tuple[List[int], float]] = []
        self.generation = 0
        
        # Créer l'objet de recherche locale stratifiée (INCHANGÉ)
        self.stratified_ls = StratifiedLocalSearch(instance_data, verbose=ls_verbose)
        
        print(f"[PBS-STRATIFIED] Initialisé: n={self.n}, p={self.p}, strates={instance_data['nbS']}")
        if self.use_parallel:
            print(f"[PBS-STRATIFIED] Mode parallèle activé: {self.n_processes} processus")
        else:
            print(f"[PBS-STRATIFIED] Mode séquentiel")
    def create_initial_solution_with_ls(self, apply_vnd: bool = True) -> Tuple[List[int], float]:
        """Crée une solution initiale avec construction INTENSIVE"""
        print(f"[PBS-STRATIFIED] Génération solution initiale INTENSIVE (VND: {apply_vnd})...")
    
        try:
            from .construction import ConstructionIntelligente
        
            construction_data = {
                'distances': self.instance_data['distances'],
                'num_nodes': self.instance_data['n'],
                'num_centers': self.instance_data['p'],
                'capacities': self.instance_data['capacity'],
                'stratum_center': self.instance_data['stratumCenter'],
                'num_strata': 1
            }
        
            # Utiliser directement votre classe optimisée
            constructor = ConstructionIntelligente(construction_data)
            
            
            
            # ===== CONSTRUCTION INTENSIVE =====
            meilleure_solution = None
            meilleur_cost = float('inf')
        
        # Alphas plus variés
            alpha_choices = [0.1,  0.2,  0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]
        
        # ESSAYER 15-20 CONSTRUCTIONS par solution
            max_essais = 15
            essai_count = 0
        
            print(f"   Exploration intensive : {max_essais} essais...")
        
            for essai in range(max_essais):
                alpha = random.choice(alpha_choices)
            
                try:
                    solution = constructor.construire(alpha=alpha, verbose=False)
                    result = self.stratified_ls.evaluate_solution(solution)
                
                    if result['feasible']:
                        cost = result['objective_value']
                        essai_count += 1
                    
                        if cost < meilleur_cost:
                            meilleure_solution = solution
                            meilleur_cost = cost
                            print(f"     Essai {essai+1}: NOUVEAU MEILLEUR {cost:.1f} (alpha={alpha})")
                        elif essai % 5 == 0:  # Afficher progression
                            print(f"     Essai {essai+1}: {cost:.1f} (alpha={alpha}) - meilleur: {meilleur_cost:.1f}")
                
                except Exception as e:
                    continue  # Ignorer erreurs, continuer exploration
        
            if meilleure_solution is None:
                print(f"   ❌ Aucune solution faisable trouvée en {max_essais} essais")
                return None, float('inf')
        
            print(f"   ✅ Meilleure construction trouvée: {meilleur_cost:.1f} ({essai_count} solutions testées)")
        
        # VND conditionnel sur la MEILLEURE solution trouvée
            if apply_vnd:
                print(f"   Construction brute: {meilleure_solution} → {meilleur_cost:.2f}")
            
                final_solution, final_cost = self.stratified_ls.recherche_locale_vnd_intelligent(meilleure_solution)
            
                improvement = ((meilleur_cost - final_cost) / meilleur_cost) * 100 if meilleur_cost > 0 else 0
            
                print(f"   Après VND: coût {final_cost:.2f} (amélioration: {improvement:+.1f}%)")
                return final_solution, final_cost
            else:
                print(f"   Solution brute: coût {meilleur_cost:.2f}")
                return meilleure_solution, meilleur_cost
            
        except Exception as e:
            print(f"   ❌ Erreur génération solution: {e}")
            return None, float('inf')
            
              #solution = constructor.construire(alpha=0.5, verbose=False)
        
        # # Le reste reste identique...
        #     result = self.stratified_ls.evaluate_solution(solution)
        #     if not result['feasible']:
        #        print(f"   ❌ Solution non faisable, nouvelle tentative...")
        #        solution = constructor.construire(alpha=0.5, verbose=False)
        #        result = self.stratified_ls.evaluate_solution(solution)
        
        #     if not result['feasible']:
        #        print(f"   ❌ Impossible de générer une solution faisable")
        #        return None, float('inf')
        
        #     initial_cost = result['objective_value']
        
        # # 3. VND Intelligent pour améliorer
        #     if self.ls_verbose:
        #       print(f"   Construction: {solution} → {initial_cost:.2f}")
        
        #     final_solution, final_cost = self.stratified_ls.recherche_locale_vnd_intelligent(solution)
        
        #     improvement = ((initial_cost - final_cost) / initial_cost) * 100 if initial_cost > 0 else 0
        
        #     if self.ls_verbose:
        #       print(f"   Après VND: {final_solution} → {final_cost:.2f} ({improvement:+.1f}%)")
        #     else:
        #       print(f"   Solution générée: coût {final_cost:.2f} (amélioration: {improvement:+.1f}%)")
        
        #       return final_solution, final_cost
        
        # except Exception as e:
        #     print(f"   ❌ Erreur génération solution: {e}")
        #     return None, float('inf')


        
    def is_too_close(self, S: List[int], cost: float) -> bool:
        """Vérifie si une solution est trop proche d'une existante"""
        if len(self.P) == 0:
            return False
    
        for existing_sol, existing_cost in self.P:
        # Distance de Hamming (nombre de centres différents)
            diff_centers = sum(1 for center in S if center not in existing_sol)
        
        # Différence de coût relative
            if existing_cost > 0:
                cost_diff_percent = abs(cost - existing_cost) / existing_cost
            else:
                cost_diff_percent = 1.0
        
        # Trop proche si MOINS de 2 centres différents ET coût très similaire
            if diff_centers < 2 and cost_diff_percent < 0.05:  # 5% de différence
                if self.ls_verbose:
                    print(f"   ⚠️ Solution trop proche: {diff_centers} centres diff, {cost_diff_percent*100:.1f}% coût")
                return True
    
            return False
        
    def update_population(self, S: List[int], cost: float) -> bool:
        """Ajoute une solution si suffisamment différente"""
        if cost == float('inf'):
            return False
            
        if self.is_too_close(S, cost):
            return False
            
        self.P.append((S.copy(), cost))
        if len(self.P) > self.population_size:
            self.P.sort(key=lambda x: x[1])
            self.P.pop()
        self.P.sort(key=lambda x: x[1])
        return True

    def apply_local_search(self, solution: List[int]) -> Tuple[List[int], float]:
        """Applique la recherche locale stratifiée à une solution"""
        try:
            # VND Intelligent (mode silencieux pour éviter trop d'affichage)
            original_verbose = self.stratified_ls.verbose
            if not self.ls_verbose:
                self.stratified_ls.verbose = False  # Mode silencieux pour PBS
            
            improved_solution, improved_cost = self.stratified_ls.recherche_locale_vnd_intelligent(solution)
            
            # Restaurer le mode verbeux original
            self.stratified_ls.verbose = original_verbose
            
            return improved_solution, improved_cost
        except Exception as e:
            if self.ls_verbose:
                print(f"   ❌ Erreur recherche locale: {e}")
            # Fallback: évaluer la solution originale
            result = self.stratified_ls.evaluate_solution(solution)
            if result['feasible']:
                return solution, result['objective_value']
            else:
                return solution, float('inf')

    def M1_stratified(self, Pj: List[int]) -> List[int]:
        """M1 - Mutation aléatoire adaptée au problème stratifié"""
        # Utiliser M1 classique mais s'assurer que les nouveaux centres sont valides
        new_solution = M1_global(Pj, self.n, self.p)
        
        # Vérifier que les centres peuvent fournir au moins la strate 0
        valid_centers = []
        for center in new_solution:
            if self.instance_data['stratumCenter'][center][0] == 1:  # Peut fournir strate 0
                valid_centers.append(center)
        
        # Si pas assez de centres valides, compléter aléatoirement
        while len(valid_centers) < self.p:
            candidate = random.randint(0, self.n - 1)
            if (candidate not in valid_centers and 
                self.instance_data['stratumCenter'][candidate][0] == 1):
                valid_centers.append(candidate)
        
        return valid_centers[:self.p]

    def M2_stratified(self, Pi: List[int]) -> List[int]:
        """M2 - Mutation dirigée avec correction obligatoire"""
        new_solution = M2_global(Pi, self.distances)
    
        # CORRECTION CRITIQUE M2
        if len(new_solution) != self.p:
           print(f"🚨 M2 RÉPARÉ: {len(new_solution)} centres → {self.p}")
           new_solution = self._repair_solution(new_solution, Pi)
    
        return new_solution

    def _repair_solution(self, broken_solution: List[int], original_solution: List[int]) -> List[int]:
        """Réparation exploratoire intelligente - évite les centres supprimés"""
    
        if len(broken_solution) > self.p:
            return broken_solution[:self.p]
        elif len(broken_solution) < self.p:
        
            print(f"🔧 Réparation exploratoire : {len(broken_solution)} → {self.p} centres")
        
        # Calculer centres supprimés = ceux dans original mais pas dans broken
            centres_supprimes = [c for c in original_solution if c not in broken_solution]
            centres_manquants = self.p - len(broken_solution)
        
            print(f"     Centres supprimés à éviter: {centres_supprimes}")
            print(f"     Centres à reconstruire: {centres_manquants}")
        
        # Utiliser votre construction intelligente
       
        # Préparer données pour construction
            construction_data = {
                'distances': self.distances,
                'num_nodes': self.n,
                'num_centers': self.p,
                'capacities': self.capacity,
                'stratum_center': self.stratumCenter,
                'num_strata': 1
            }
        
        # Créer constructeur
            constructor = ConstructionIntelligente(construction_data)
        
        # RECONSTRUCTION INTELLIGENTE
            centres_places = broken_solution.copy()
            centres_interdits = set(broken_solution + centres_supprimes)  # Éviter déjà placés ET supprimés
        
            print(f"     Centres interdits: {centres_interdits}")
        
        # Ajouter les centres manquants un par un
            for i in range(centres_manquants):
                print(f"     Reconstruction centre {i+1}/{centres_manquants}")
            
            # Candidats valides (évitent les centres supprimés)
                candidats_restants = []
                for j in range(constructor.n):
                    if (j not in centres_interdits and 
                        constructor.stratum_center[j][0] == 1):
                        candidats_restants.append(j)
            
                print(f"       Candidats disponibles: {len(candidats_restants)}")
            
            # UTILISER VOTRE CONSTRUCTION INTELLIGENTE
                scores_gamma = constructor.calculer_scores_batch(candidats_restants, centres_places)
            
            # Votre RCL + sélection biaisée
            
            
                rcl = construire_rcl_optimized(scores_gamma, alpha=0.4)
                centre_choisi = selection_biaisee_optimized(rcl, scores_gamma)
            
                print(f"       Centre intelligent ajouté: {centre_choisi}")
            
                centres_places.append(centre_choisi)
                centres_interdits.add(centre_choisi)
        
            print(f"     ✅ Réparation intelligente terminée: {centres_places}")
            return centres_places
    
        return broken_solution

    def X1_stratified(self, Pi: List[int], Pj: List[int]) -> List[int]:
        """X1 - Crossover aléatoire adapté"""
        return X1_global(Pi, Pj, self.n, self.p)

    def X2_stratified(self, Pi: List[int], Pj: List[int]) -> Tuple[List[int], List[int]]:
        """X2 - Crossover phénotype avec réparation"""
        child1, child2 = X2_global(Pi, Pj, self.n, self.p, self.distances)
    
        # Réparer les deux enfants si nécessaire
        if len(child1) != self.p:
           child1 = self._repair_solution(child1, Pi)
        if len(child2) != self.p:
           child2 = self._repair_solution(child2, Pj)
    
        return child1, child2

    def process_pair_stratified(self, Pi: List[int], Pj: List[int]) -> List[Tuple[List[int], float]]:
        """Traite une paire de parents avec opérateurs stratifiés"""
        offspring = []
        
        try:
            # M1(Pj) + LS
            m1_child = self.M1_stratified(Pj)
            m1_improved, m1_cost = self.apply_local_search(m1_child)
            offspring.append((m1_improved, m1_cost))
            if not self.ls_verbose and m1_cost != float('inf'):
                print(f"      M1: {m1_cost:.2f}", end="")
            
            # M2(Pi) + LS  
            m2_child = self.M2_stratified(Pi)
            m2_improved, m2_cost = self.apply_local_search(m2_child)
            offspring.append((m2_improved, m2_cost))
            if not self.ls_verbose and m2_cost != float('inf'):
                print(f" M2: {m2_cost:.2f}", end="")
            
            # X1(Pi, Pj) + LS
            x1_child = self.X1_stratified(Pi, Pj)
            x1_improved, x1_cost = self.apply_local_search(x1_child)
            offspring.append((x1_improved, x1_cost))
            if not self.ls_verbose and x1_cost != float('inf'):
                print(f" X1: {x1_cost:.2f}", end="")
            
            # X2(Pi, Pj) + LS pour les deux enfants
            x2_child1, x2_child2 = self.X2_stratified(Pi, Pj)
            
            x2_improved1, x2_cost1 = self.apply_local_search(x2_child1)
            offspring.append((x2_improved1, x2_cost1))
            if not self.ls_verbose and x2_cost1 != float('inf'):
                print(f" X2a: {x2_cost1:.2f}", end="")
            
            x2_improved2, x2_cost2 = self.apply_local_search(x2_child2)
            offspring.append((x2_improved2, x2_cost2))
            if not self.ls_verbose and x2_cost2 != float('inf'):
                print(f" X2b: {x2_cost2:.2f}")
            elif not self.ls_verbose:
                print("")  # Nouvelle ligne
            
        except Exception as e:
            if self.ls_verbose:
                print(f"   ❌ Erreur traitement paire: {e}")
        
        return offspring

    # NOUVELLE MÉTHODE - Initialisation parallèle
    def initialize_population_parallel(self):
        """Initialise la population en parallèle"""
        print(f"[PBS-STRATIFIED] Initialisation population parallèle ({self.population_size} solutions)...")
        init_start = time.time()
        
        if self.use_parallel:
            # Initialisation en parallèle
            with Pool(processes=self.n_processes, 
                     initializer=init_stratified_worker, 
                     initargs=(self.instance_data, int(time.time()))) as pool:
                
                args_list = [(i, self.instance_data) for i in range(self.population_size * 4)]
                results = pool.map(pbs_init_worker, args_list)
                
                # Filtrer les résultats valides
                valid_results = [(sol, cost) for sol, cost in results if cost != float('inf')]
                
                # Prendre les meilleures solutions
                valid_results.sort(key=lambda x: x[1])
                
                for solution, cost in valid_results[:self.population_size]:
                    if self.update_population(solution, cost):
                        print(f"   ✅ Solution {len(self.P)}/{self.population_size}: coût {cost:.2f}")
        else:
            # Fallback séquentiel (votre méthode originale)
            attempts = 0
            max_attempts = self.population_size * 5
            
            while len(self.P) < self.population_size and attempts < max_attempts:
                attempts += 1
                solution, cost = self.create_initial_solution_with_ls()
                
                if cost != float('inf'):
                    if self.update_population(solution, cost):
                        print(f"   ✅ Solution {len(self.P)}/{self.population_size}: coût {cost:.2f}")
        
        # Trier par coût
        self.P.sort(key=lambda x: x[1])
        
        init_time = time.time() - init_start
        print(f"[PBS-STRATIFIED] Initialisation terminée en {init_time:.2f}s")
        print(f"   Population: {len(self.P)} solutions, meilleur = {self.P[0][1]:.2f}\n")
    def initialize_population(self):
        """Initialise la population avec mix VND/non-VND"""
        print(f"[PBS-STRATIFIED] Initialisation population mixte ({self.population_size} solutions)...")
        init_start = time.time()
    
    # Stratégie mixte
       # Essayez :
        nb_avec_vnd = self.population_size - 2  # Garde toujours 2 sans VND
        nb_sans_vnd = 2
        print(f"   Stratégie: {nb_avec_vnd} avec VND + {nb_sans_vnd} sans VND")
    
        attempts = 0
        max_attempts = self.population_size * 5
    
    # Phase 1: Générer solutions avec VND (élites)
        print(f"   Phase 1: Génération {nb_avec_vnd} solutions avec VND...")
        for i in range(nb_avec_vnd):
            while attempts < max_attempts:
                attempts += 1
                solution, cost = self.create_initial_solution_with_ls(apply_vnd=True)
            
                if cost != float('inf'):
                    if self.update_population(solution, cost):
                        print(f"   ✅ Elite {len(self.P)}: coût {cost:.2f}")
                        break
    
    # Phase 2: Générer solutions sans VND (diversité)
        print(f"   Phase 2: Génération {nb_sans_vnd} solutions sans VND...")
        for i in range(nb_sans_vnd):
            while attempts < max_attempts and len(self.P) < self.population_size:
                attempts += 1
                solution, cost = self.create_initial_solution_with_ls(apply_vnd=False)
            
                if cost != float('inf'):
                    if self.update_population(solution, cost):
                        print(f"   ✅ Diverse {len(self.P)}: coût {cost:.2f}")
                        break
    
    # Remplissage forcé si nécessaire
        while len(self.P) < self.population_size and attempts < max_attempts:
            attempts += 1
            solution, cost = self.create_initial_solution_with_ls(apply_vnd=False)
            if cost != float('inf'):
                self.update_population(solution, cost)
    
        self.P.sort(key=lambda x: x[1])
    
        init_time = time.time() - init_start
        print(f"[PBS-STRATIFIED] Initialisation terminée en {init_time:.2f}s")
        print(f"   Population: {len(self.P)} solutions, meilleur = {self.P[0][1]:.2f}")
        print(f"   Écart min-max: {self.P[-1][1] - self.P[0][1]:.2f}\n")
        # AJOUTEZ CES LIGNES ICI ⬇️
        print(f"[PBS-STRATIFIED] === POPULATION INITIALE DÉTAILLÉE ===")
        for i, (solution, cost) in enumerate(self.P):
            print(f"   Solution {i+1}: {solution} → coût {cost:.2f}")
        print(f"========================================================\n")
        
    # NOUVELLE MÉTHODE - Génération parallèle  
    def perform_generation_parallel(self):
        """Effectue une génération en parallèle"""
        print(f"[PBS-STRATIFIED] Génération {self.generation+1} (mode {'parallèle' if self.use_parallel else 'séquentiel'})")
        gen_start_time = time.time()
        
        improvements = 0
        total_pairs = 0
        
        if self.use_parallel and len(self.P) > 1:
            # Mode parallèle
            pairs_args = []
            for i, (Pi, Pi_cost) in enumerate(self.P):
                for j, (Pj, Pj_cost) in enumerate(self.P):
                    if i != j:
                        pairs_args.append((i, j, Pi, Pj, self.n, self.p))
            
            total_pairs = len(pairs_args)
           
            if pairs_args:
                with Pool(processes=self.n_processes, 
                         initializer=init_stratified_worker, 
                         initargs=(self.instance_data, int(time.time()) + self.generation)) as pool:
                    
                    all_results = pool.map(process_stratified_pair_worker, pairs_args)
                    
                    # Traiter tous les résultats
                    for pair_results in all_results:
                        for child, cost in pair_results:
                            if cost != float('inf') and self.update_population(child, cost):
                                improvements += 1
        else:
            # Mode séquentiel (votre méthode originale)
            for i, (Pi, Pi_cost) in enumerate(self.P):
                for j, (Pj, Pj_cost) in enumerate(self.P):
                    if i == j:
                        continue
                    
                    total_pairs += 1
                    if self.ls_verbose:
                        print(f"   Paire {i}-{j}: Pi({Pi_cost:.2f}) × Pj({Pj_cost:.2f})")
                    
                    # Traiter la paire (mode séquentiel)
                    offspring = self.process_pair_stratified(Pi, Pj)
                    
                    # Ajouter les descendants valides
                    for child, cost in offspring:
                        if cost != float('inf') and self.update_population(child, cost):
                            improvements += 1
                            if self.ls_verbose:
                                print(f"     ✅ Nouveau: {child} → {cost:.2f}")
        
        self.generation += 1
        gen_time = time.time() - gen_start_time
        
        print(f"[PBS-STRATIFIED] Gen {self.generation}: {total_pairs} paires, "
              f"{improvements} améliorations, meilleur = {self.P[0][1]:.2f} "
              f"(temps: {gen_time:.2f}s)\n")

    def perform_generation(self):
        """Effectue une génération (mode séquentiel pour problème stratifié)"""
        print(f"[PBS-STRATIFIED] Génération {self.generation+1}")
        gen_start_time = time.time()
        
        improvements = 0
        total_pairs = 0
        
        for i, (Pi, Pi_cost) in enumerate(self.P):
            for j, (Pj, Pj_cost) in enumerate(self.P):
                if i == j:
                    continue
                
                total_pairs += 1
                if self.ls_verbose:
                    print(f"   Paire {i}-{j}: Pi({Pi_cost:.2f}) × Pj({Pj_cost:.2f})")
                
                # Traiter la paire (mode silencieux sauf si ls_verbose=True)
                offspring = self.process_pair_stratified(Pi, Pj)
                
                # Ajouter les descendants valides
                for child, cost in offspring:
                    if cost != float('inf') and self.update_population(child, cost):
                        improvements += 1
                        if self.ls_verbose:
                            print(f"     ✅ Nouveau: {child} → {cost:.2f}")
        
        self.generation += 1
        gen_time = time.time() - gen_start_time
        
        print(f"[PBS-STRATIFIED] Gen {self.generation}: {total_pairs} paires, "
              f"{improvements} améliorations, meilleur = {self.P[0][1]:.2f} "
              f"(temps: {gen_time:.2f}s)\n")

    # MÉTHODE MODIFIÉE - run() avec choix parallèle/séquentiel
    
    
    def collect_all_offspring(self) -> List[Tuple[List[int], float, str]]:
        """Collecte tous les descendants de toutes les paires SANS VND"""
        print(f"[PBS-STRATIFIED] Collecte des descendants (évaluation Gurobi seulement)...")
    
        all_offspring = []
        total_pairs = 0
    
        for i, (Pi, Pi_cost) in enumerate(self.P):
            for j, (Pj, Pj_cost) in enumerate(self.P):
                if i == j:
                   continue
            
                total_pairs += 1
            
                try:
                # M1(Pj) - SANS VND
                    m1_child = self.M1_stratified(Pj)
                    result = self.stratified_ls.evaluate_solution(m1_child)
                    if result['feasible']:
                        all_offspring.append((m1_child, result['objective_value'], f"M1_{i}_{j}"))
                
                # M2(Pi) - SANS VND  
                    m2_child = self.M2_stratified(Pi)
                    result = self.stratified_ls.evaluate_solution(m2_child)
                    if result['feasible']:
                        all_offspring.append((m2_child, result['objective_value'], f"M2_{i}_{j}"))
                
                # X1(Pi, Pj) - SANS VND
                    x1_child = self.X1_stratified(Pi, Pj)
                    result = self.stratified_ls.evaluate_solution(x1_child)
                    if result['feasible']:
                        all_offspring.append((x1_child, result['objective_value'], f"X1_{i}_{j}"))
                
                # X2(Pi, Pj) - SANS VND pour les deux enfants
                    x2_child1, x2_child2 = self.X2_stratified(Pi, Pj)
                
                    result1 = self.stratified_ls.evaluate_solution(x2_child1)
                    if result1['feasible']:
                        all_offspring.append((x2_child1, result1['objective_value'], f"X2a_{i}_{j}"))
                
                    result2 = self.stratified_ls.evaluate_solution(x2_child2)
                    if result2['feasible']:
                        all_offspring.append((x2_child2, result2['objective_value'], f"X2b_{i}_{j}"))
                
                except Exception as e:
                    if self.ls_verbose:
                        print(f"   ❌ Erreur paire {i}-{j}: {e}")
    
        print(f"   → {len(all_offspring)} descendants collectés de {total_pairs} paires")
        return all_offspring
    
    
    def apply_selective_vnd(self, all_offspring: List[Tuple[List[int], float, str]], top_k: int = 25) -> List[Tuple[List[int], float, str]]:
        """Applique VND seulement sur les top_k meilleurs descendants"""
    
        if not all_offspring:
            return []
    
    # Trier par coût croissant (meilleurs en premier)
        all_offspring.sort(key=lambda x: x[1])
    
        print(f"[PBS-STRATIFIED] VND sélectif sur les {min(top_k, len(all_offspring))} meilleurs descendants")
        print(f"   Coûts bruts: {[round(cost, 1) for _, cost, _ in all_offspring[:10]]}...")
    
        improved_offspring = []
        vnd_count = 0
    
        for i, (solution, cost, origin) in enumerate(all_offspring):
            if i < top_k and cost != float('inf'):
            # Appliquer VND
                vnd_count += 1
                if not self.ls_verbose:
                     print(f"      VND {vnd_count}/{min(top_k, len(all_offspring))}: {cost:.1f} → ", end="")
            
                improved_solution, improved_cost = self.apply_local_search(solution)
                improved_offspring.append((improved_solution, improved_cost, f"VND_{origin}"))
            
                if not self.ls_verbose:
                    improvement = cost - improved_cost
                    print(f"{improved_cost:.1f} ({improvement:+.1f})")
            else:
            # Garder sans VND
                improved_offspring.append((solution, cost, origin))
    
        print(f"   → {vnd_count} VND appliqués, {len(all_offspring) - vnd_count} solutions gardées brutes")
        return improved_offspring
    
    
    def perform_generation_selective_vnd(self, top_k_vnd: int = 25):
        """Génération avec VND sélectif"""
        print(f"[PBS-STRATIFIED] Génération {self.generation+1} (VND sélectif top {top_k_vnd})")
        gen_start_time = time.time()
    
    # Étape 1: Collecter tous les descendants SANS VND
        all_offspring = self.collect_all_offspring()
    
        if not all_offspring:
            print("   ❌ Aucun descendant généré")
            return
    
    # Étape 2: VND sélectif
        improved_offspring = self.apply_selective_vnd(all_offspring, top_k_vnd)
    
    # Étape 3: Mise à jour population
        improvements = 0
        for child, cost, origin in improved_offspring:
            if cost != float('inf') and self.update_population(child, cost):
                improvements += 1
                if self.ls_verbose:
                    print(f"     ✅ Nouveau ({origin}): {child} → {cost:.2f}")
    
        self.generation += 1
        gen_time = time.time() - gen_start_time
    
        print(f"[PBS-STRATIFIED] Gen {self.generation}: {len(all_offspring)} descendants, "
          f"{top_k_vnd} VND, {improvements} améliorations, "
          f"meilleur = {self.P[0][1]:.2f} (temps: {gen_time:.2f}s)\n")




    def run(
        self,
        target_cost: Optional[float] = None,
        max_generations: int = 1
    ) -> Tuple[List[int], float]:
        """Lance l'algorithme PBS stratifié"""
        
        # Initialisation (parallèle ou séquentielle)
        if self.use_parallel:
            self.initialize_population_parallel()
        else:
            self.initialize_population()  # Votre méthode originale
        
        if len(self.P) == 0:
            print("[PBS-STRATIFIED] ❌ Aucune solution initiale générée")
            return [], float('inf')
        
        # Boucle principale
        generations_start = time.time()
        
        while self.generation < max_generations:
            if target_cost is not None and self.P[0][1] <= target_cost:
                print(f"[PBS-STRATIFIED] 🎯 Objectif atteint: {self.P[0][1]:.2f} ≤ {target_cost}")
                break
            
            # Génération (parallèle ou séquentielle)
            if self.use_parallel:
                self.perform_generation_parallel()
            else:
                # self.perform_generation()
                self.perform_generation_selective_vnd(top_k_vnd=40) # Votre méthode originale
        
        # Résultats finaux
        total_time = time.time() - generations_start
        best_solution, best_cost = self.P[0]
        
        print(f"[PBS-STRATIFIED] === RÉSUMÉ FINAL ===")
        print(f"   Générations: {self.generation}")
        print(f"   Mode: {'Parallèle' if self.use_parallel else 'Séquentiel'}")
        print(f"   Temps total: {total_time:.2f}s")
        print(f"   Meilleure solution: {best_solution}")
        print(f"   Meilleur coût: {best_cost:.2f}")
        print(f"   ============================\n")
        
        return best_solution, best_cost
# INTERFACE MODIFIÉE


def run_stratified_pbs(
    instance_data: Dict,
    target_cost: Optional[float] = None,
    max_generations: int = 1,
    ls_verbose: bool = False,
    use_parallel: bool = True,  # NOUVEAU PARAMÈTRE
    n_processes: Optional[int] = None  # NOUVEAU PARAMÈTRE
) -> Tuple[List[int], float]:
    """Interface simplifiée pour exécuter PBS stratifié"""
    
    pbs = StratifiedPBSAlgorithm(
        instance_data, 
        ls_verbose=ls_verbose,
        use_parallel=use_parallel,
        n_processes=n_processes
    )
    return pbs.run(target_cost, max_generations)
