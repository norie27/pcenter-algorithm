


import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# En haut du fichier, avec vos autres imports
from src.algorithms.construction import ConstructionIntelligente, construire_rcl_optimized, selection_biaisee_optimized
from src.models.stratified import stratified_with_p_knowing_center_model
from src.models.stratified_utils import compute_objective, variables_unmapping
from gurobipy import GRB

import numpy as np
import random
import math
import hashlib
from typing import List, Optional, Tuple, Dict
from numba import jit, njit

# ===== FONCTIONS NUMBA OPTIMISÉES (VOTRE CODE EXISTANT) =====
@njit
def calculer_vraie_nocivite_numba(centre_idx, unmapped_w, distances_matrix):
    """Calcul nocivité ultra-rapide avec Numba"""
    max_distance_B = 0.0
    nb_clients = 0
    
    for s in range(unmapped_w.shape[0]):
        for j in range(unmapped_w.shape[2]):
            if unmapped_w[s, centre_idx, j] > 0.5:
                distance = distances_matrix[j, centre_idx]
                if distance > max_distance_B:
                    max_distance_B = distance
                nb_clients += 1
    
    return max_distance_B, nb_clients

@njit
def calculer_toutes_nocivites_numba(solution_array, unmapped_w, distances_matrix):
    """Calcul batch de toutes les nocivités"""
    nocivites = np.zeros(len(solution_array))
    
    for i in range(len(solution_array)):
        centre = solution_array[i]
        max_dist, nb_clients = calculer_vraie_nocivite_numba(centre, unmapped_w, distances_matrix)
        
        # Calcul redondance (simplifié pour Numba)
        proximite_min = 999999.0
        for j in range(len(solution_array)):
            if i != j:
                autre_centre = solution_array[j]
                distance = distances_matrix[centre, autre_centre]
                if distance < proximite_min:
                    proximite_min = distance
        
        score_redondance = max(0.0, 50.0 - proximite_min) if proximite_min != 999999.0 else 0.0
        
        nocivites[i] = 2.0 * max_dist + 0.5 * nb_clients + 1.5 * score_redondance
    
    return nocivites
@njit
def calculer_distances_moyennes_numba(distances_matrix, clients_array, candidat):
    """Calcul optimisé des distances moyennes avec Numba"""
    if len(clients_array) == 0:
        return 100.0
    
    total = 0.0
    for i in range(len(clients_array)):
        client = clients_array[i]
        total += distances_matrix[client, candidat]
    
    return total / len(clients_array)

@njit
def calculer_distance_min_numba(distances_matrix, candidat, centres_array):
    """Calcul optimisé de la distance minimale avec Numba"""
    if len(centres_array) == 0:
        return 1.0
    
    min_distance = 999999.0
    for i in range(len(centres_array)):
        centre = centres_array[i]
        distance = distances_matrix[candidat, centre]
        if distance < min_distance:
            min_distance = distance
    
    return min_distance

@njit
def construire_rcl_numba(scores_array, candidats_array, alpha):
    """Construction RCL optimisée avec Numba"""
    if len(scores_array) == 0:
        return np.array([0], dtype=np.int32)
    
    gamma_max = scores_array[0]
    gamma_min = scores_array[0]
    
    for i in range(len(scores_array)):
        if scores_array[i] > gamma_max:
            gamma_max = scores_array[i]
        if scores_array[i] < gamma_min:
            gamma_min = scores_array[i]
    
    seuil = gamma_max - alpha * (gamma_max - gamma_min)
    
    count = 0
    for i in range(len(scores_array)):
        if scores_array[i] >= seuil:
            count += 1
    
    if count == 0:
        return np.array([candidats_array[0]], dtype=np.int32)
    
    rcl_candidats = np.zeros(count, dtype=np.int32)
    idx = 0
    for i in range(len(scores_array)):
        if scores_array[i] >= seuil:
            rcl_candidats[idx] = candidats_array[i]
            idx += 1
    
    return rcl_candidats

# ===== NOUVELLES FONCTIONS NUMBA POUR CALCULS BATCH =====

@njit
def calculer_scores_batch_numba(distances_matrix, clients_array, candidats_array, centres_array):
    """Calcul batch optimisé des scores pour tous les candidats"""
    n_candidats = len(candidats_array)
    scores = np.zeros(n_candidats, dtype=np.float64)
    
    for i in range(n_candidats):
        candidat = candidats_array[i]
        
        # Score de service (proximité aux clients secours)
        if len(clients_array) > 0:
            total_distance = 0.0
            for j in range(len(clients_array)):
                client = clients_array[j]
                total_distance += distances_matrix[client, candidat]
            distance_moyenne = total_distance / len(clients_array)
            score_services = 200.0 - distance_moyenne
        else:
            score_services = 1.0
        
        # Distance de dispersion
        if len(centres_array) > 0:
            min_distance = 999999.0
            for k in range(len(centres_array)):
                centre = centres_array[k]
                distance = distances_matrix[candidat, centre]
                if distance < min_distance:
                    min_distance = distance
            distance_dispersion = min_distance
        else:
            distance_dispersion = 1.0
        
        scores[i] = score_services * distance_dispersion
    
    return scores


@njit
def extraire_distance_B_max_centre_numba(centre_idx, unmapped_w, distances_matrix):
    """Extrait SEULEMENT la distance B max d'un centre (pour objectif pur)"""
    max_distance_B = 0.0
    
    for s in range(unmapped_w.shape[0]):
        for j in range(unmapped_w.shape[2]):
            if unmapped_w[s, centre_idx, j] > 0.5:
                distance = distances_matrix[j, centre_idx]
                if distance > max_distance_B:
                    max_distance_B = distance
    
    return max_distance_B


# ===== VND CLASSIQUE (VOTRE CODE EXISTANT) =====

def recherche_locale_vnd_classique(solution_initiale, evaluator):
    """VND classique selon l'article"""
    solution_courante = solution_initiale.copy()
    result = evaluator.evaluate_solution(solution_courante)
    cout_courant = result['objective_value']
    
    print(f"VND classique - Solution initiale: {solution_courante}")
    print(f"   Coût initial: {cout_courant}")
    
    amelioration_globale = True
    iteration = 0
    max_iterations = 4
    
    while amelioration_globale and iteration < max_iterations:
        amelioration_globale = False
        iteration += 1
        
        print(f"\n--- Itération VND {iteration} ---")
        
        print(" Phase N1: Center Repositioning")
        solution_courante, cout_courant, amelioration_n1 = evaluator.voisinage_repositioning(
            solution_courante, cout_courant
        )
        
        if amelioration_n1:
            print(f"   ✅ Amélioration N1: nouveau coût = {cout_courant}")
            amelioration_globale = True
            continue
        
        print(" Phase N2: Center Swap")
        solution_courante, cout_courant, amelioration_n2 = evaluator.voisinage_swap(
            solution_courante, cout_courant
        )
        
        if amelioration_n2:
            print(f"   ✅ Amélioration N2: nouveau coût = {cout_courant}")
            amelioration_globale = True
    
    print(f"\n VND terminé après {iteration} itérations")
    print(f"   Solution finale: {solution_courante}")
    print(f"   Coût final: {cout_courant}")
    
    return solution_courante, cout_courant

# ===== CLASSE OPTIMISÉE AVEC CACHE =====

class StratifiedLocalSearch:
    """Version avec VND Intelligent + Cache d'évaluation + Optimisations batch"""

    def __init__(self, instance_data: dict, verbose: bool = False):
        # Données d'instance (format original)
        self.n = instance_data['n']
        self.p = instance_data['p']
        self.nbS = instance_data['nbS']
        self.distances = instance_data['distances']
        self.capacity = instance_data['capacity']
        self.stratum = instance_data['stratum']
        self.stratumCenter = instance_data['stratumCenter']
        self.alpha = instance_data['alpha']
        self.verbose = verbose
        
        # Conversion pour gurobi
        self.instance_data_gurobi = self._convert_to_gurobi_format(instance_data)
        
        # ===== NOUVEAUTÉS: CACHE ET OPTIMISATIONS =====
        self.evaluation_cache = {}  # Cache des évaluations
        self.cache_hits = 0         # Statistiques cache
        self.cache_misses = 0
        
        # Matrices NumPy pré-calculées pour Numba
        self.distances_np = np.array(self.distances, dtype=np.float64)

    def _convert_to_gurobi_format(self, instance_data):
        """Convertit les données au format attendu par Gurobi"""
        return {
            'distances': instance_data['distances'],
            'num_nodes': instance_data['n'],
            'num_centers': instance_data['p'],
            'demands': instance_data['demand'],
            'capacities': instance_data['capacity'],
            'alpha': instance_data['alpha'],
            'stratum': instance_data['stratum'],
            'stratum_center': instance_data['stratumCenter'],
            'fonction': 'B',
            'num_strata': 1
        }

    def _solution_to_key(self, centers: List[int]) -> str:
        """Convertit une solution en clé de cache unique"""
        # Trier pour éviter [1,2,3] ≠ [3,1,2]
        centers_sorted = tuple(sorted(centers))
        return str(centers_sorted)

    def intelligent_construction(self) -> List[int]:
        """Construction intelligente avec RCL et sélection biaisée (VOTRE CODE)"""
        if self.verbose:
            print("[CONSTRUCTION_INTELLIGENT] Construction intelligente avec RCL complète")
        
        from src.algorithms.construction import construction_intelligente
        
        construction_data = {
            'distances': self.distances,
            'num_nodes': self.n,
            'num_centers': self.p,
            'capacities': self.capacity,
            'stratum_center': self.stratumCenter,
            'num_strata': 1
        }
        
        centers = construction_intelligente(construction_data, alpha=0.5)
        
        if self.verbose:
            print(f"[CONSTRUCTION_INTELLIGENT] Solution avec RCL: {centers}")
        
        return centers

    def evaluate_solution(self, centers: List[int]) -> dict:
        """Évaluation avec CACHE d'évaluation pour éviter les recalculs"""
        if self.verbose:
            print(f"[EVALUATION] Évaluation de {centers}")
        
        # ===== NOUVEAUTÉ: VÉRIFIER LE CACHE D'ABORD =====
        cache_key = self._solution_to_key(centers)
        
        if cache_key in self.evaluation_cache:
            self.cache_hits += 1
            cached_result = self.evaluation_cache[cache_key].copy()
            cached_result['centers'] = centers  # Restaurer l'ordre original
            
            if self.verbose:
                print(f"  💾 CACHE HIT! Coût: {cached_result['objective_value']}")
                print(f"     Cache stats: {self.cache_hits} hits, {self.cache_misses} misses")
            
            return cached_result
        
        # ===== PAS DANS LE CACHE: CALCUL GUROBI =====
        self.cache_misses += 1
        
        try:
            centers_bool = [False] * self.n
            for pos in centers:
                centers_bool[pos] = True

            model, x, w, y, A, B = stratified_with_p_knowing_center_model(
                self.instance_data_gurobi, centers_bool
            )
            
            # SILENCER GUROBI
            # NOUVEAU CODE - GUROBI TURBO MODE
            model.setParam('OutputFlag', 0)
            model.setParam('LogToConsole', 0)
            model.setParam('Threads', 1)           # 1 seul thread (évite contention)
            model.setParam('Presolve', 1)          # Presolve minimal
            model.setParam('Heuristics', 0.9)      # Maximum d'heuristiques
            model.setParam('Cuts', 0)              # Pas de génération de coupes
            model.setParam('MIPFocus', 1)          # Focus sur faisabilité, pas optimalité

# PARAMÈTRES ADAPTATIFS SELON LA TAILLE
            if self.n >= 400:
    # Grandes instances (400+ nœuds) - Plus permissif
               model.setParam('TimeLimit', 4.0)       # 2 secondes (comme vous avez)
               model.setParam('MIPGap', 0.06)         # 25% d'écart (plus permissif)
               
            elif self.n >= 200:
    # Instances moyennes - Équilibré
               model.setParam('TimeLimit', 2.5)       # 500ms
               model.setParam('MIPGap', 0.03)         # 15% d'écart
            else:
    # Petites instances (≤200 nœuds) - Précis
               model.setParam('TimeLimit', 0.5)      # 50ms (rapide)
               model.setParam('MIPGap', 0.05)         # 10% d'écart (comme vous aviez)
            
            model.optimize()
            
            if model.status == GRB.OPTIMAL or model.status == GRB.SUBOPTIMAL:
                unmapped_x, unmapped_w = variables_unmapping(self.instance_data_gurobi, x, w)

                obj_gurobi = compute_objective(
                    self.instance_data_gurobi['fonction'], A, B, 
                    self.instance_data_gurobi['num_strata']
                )
                objective_value = obj_gurobi.getValue()
                
                result = {
                    'objective_value': objective_value,
                    'centers': centers,
                    'feasible': True,
                    'status': 'optimal',
                    'primary_assignments': unmapped_x,
                    'backup_assignments': unmapped_w
                }
                
                # ===== AJOUTER AU CACHE =====
                self.evaluation_cache[cache_key] = result.copy()
                
                if self.verbose:
                    print(f"  → Coût: {objective_value} (ajouté au cache)")
                    print(f"     Cache stats: {self.cache_hits} hits, {self.cache_misses} misses")
                    self._print_basic_assignments(unmapped_x, unmapped_w, centers)

                return result
            else:
                result = {
                    'objective_value': float('inf'),
                    'centers': centers,
                    'feasible': False,
                    'status': 'infeasible'
                }
                
                # Mettre aussi les infaisables en cache
                self.evaluation_cache[cache_key] = result.copy()
                
                if self.verbose:
                    print(f"  ❌ Solution non optimale (status={model.status})")
                
                return result
                
        except Exception as e:
            if self.verbose:
                print(f"  ❌ Erreur d'évaluation: {e}")
            
            return {
                'objective_value': float('inf'),
                'centers': centers,
                'feasible': False,
                'status': 'error'
            }

    def clear_cache(self):
        """Vider le cache (utile pour l'algorithme génétique)"""
        self.evaluation_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
        if self.verbose:
            print("🗑️ Cache d'évaluation vidé")

    def get_cache_stats(self) -> dict:
        """Statistiques du cache"""
        total_evals = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_evals * 100) if total_evals > 0 else 0
        
        return {
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'total_evaluations': total_evals,
            'hit_rate_percent': hit_rate,
            'cache_size': len(self.evaluation_cache)
        }

    def _print_basic_assignments(self, unmapped_x, unmapped_w, centers):
        """Affichage basique des assignations (VOTRE CODE)"""
        print(f"\n ASSIGNATIONS POUR CENTRES {centers}:")
        
        print(" Assignations principales:")
        primary_count = 0
        for s in range(unmapped_x.shape[0]):
            for i in range(unmapped_x.shape[1]):
                for j in range(unmapped_x.shape[2]):
                    if unmapped_x[s, i, j] > 0.5:
                        distance = self.distances[j][i]
                        print(f"   Client {j} → Centre {i} (distance: {distance:.1f})")
                        primary_count += 1
        
        print(" Assignations secours:")
        backup_count = 0
        distances_B = []
        for s in range(unmapped_w.shape[0]):
            for i in range(unmapped_w.shape[1]):
                for j in range(unmapped_w.shape[2]):
                    if unmapped_w[s, i, j] > 0.5:
                        distance = self.distances[j][i]
                        print(f"   Client {j} → Centre {i} (distance B: {distance:.1f})")
                        distances_B.append(distance)
                        backup_count += 1
        
        max_distance_B = max(distances_B) if distances_B else 0
        print(f"\n✅ Résumé:")
        print(f"   • {primary_count} assignations principales")
        print(f"   • {backup_count} assignations secours") 
        print(f"   • Distance B maximale: {max_distance_B:.1f}")
        print("-" * 40)

    # ===== VND INTELLIGENT (VOTRE LOGIQUE PRÉSERVÉE) =====
    
    def recherche_locale_vnd_intelligent(self, solution_initiale):
        """VND avec 3 voisinages séparés : N1 → N2 → N3"""
        solution_courante = solution_initiale.copy()
        result = self.evaluate_solution(solution_courante)
        cout_courant = result['objective_value']
    
        print(f" VND Multi-Voisinages - Solution initiale: {solution_courante}")
        print(f"   Coût initial: {cout_courant}")
    
        amelioration_globale = True
        iteration = 0
        max_iterations = 10
    
        while amelioration_globale and iteration < max_iterations:
            amelioration_globale = False
            iteration += 1
        
            print(f"\n--- Itération VND {iteration} ---")
        
        # VOISINAGE N1 : Rapprochement géographique
            print(" Phase N1: Rapprochement Géographique")
            solution_courante, cout_courant, amelioration_n1 = self.voisinage_rapprochement_geographique(
            solution_courante, cout_courant
            )
        
            if amelioration_n1:
                print(f"   ✅ Amélioration N1: nouveau coût = {cout_courant}")
                amelioration_globale = True
                continue  # Retour à N1
        
        # VOISINAGE N2 : Zones de moindre conflit  
            print(" Phase N2: Zones de Moindre Conflit")
            solution_courante, cout_courant, amelioration_n2 = self.voisinage_zones_conflit(
            solution_courante, cout_courant
            )
        
            if amelioration_n2:
                print(f"   ✅ Amélioration N2: nouveau coût = {cout_courant}")
                amelioration_globale = True
                continue  # Retour à N1
        
        # VOISINAGE N3 : Destruction-reconstruction biaisée
            print(" Phase N3: Destruction-Reconstruction")
            solution_courante, cout_courant, amelioration_n3 = self.voisinage_destruction_reconstruction(
            solution_courante, cout_courant
            )
        
            if amelioration_n3:
                print(f"   ✅ Amélioration N3: nouveau coût = {cout_courant}")
                amelioration_globale = True
            # Continue (retour à N1)
    
        print(f"\n VND Multi-Voisinages terminé après {iteration} itérations")
        print(f"   Solution finale: {solution_courante}")
        print(f"   Coût final: {cout_courant}")
    
    # Afficher stats cache
        stats = self.get_cache_stats()
        print(f"📊 Cache stats: {stats['hit_rate_percent']:.1f}% hits ({stats['cache_hits']}/{stats['total_evaluations']})")
    
        return solution_courante, cout_courant

    def identifier_centre_problematique(self, solution):
        """Identifie le centre qui cause la plus grande distance B (VOTRE CODE)"""
        result = self.evaluate_solution(solution)
        
        if not result['feasible']:
            return solution[0], 0
        
        unmapped_w = result['backup_assignments']
        distances_B_par_centre = {}
        
        for centre_idx in range(unmapped_w.shape[1]):
            if centre_idx not in solution:
                continue
                
            distances_secours = []
            
            for s in range(unmapped_w.shape[0]):
                for j in range(unmapped_w.shape[2]):
                    if unmapped_w[s, centre_idx, j] > 0.5:
                        distance_B = self.distances[j][centre_idx]
                        distances_secours.append(distance_B)
            
            if distances_secours:
                distances_B_par_centre[centre_idx] = max(distances_secours)
                print(f"     Centre {centre_idx}: max distance B = {max(distances_secours):.1f} "
                      f"({len(distances_secours)} clients secours)")
            else:
                print(f"     Centre {centre_idx}: aucune assignation secours")
        
        if not distances_B_par_centre:
            print(f"    Aucun centre n'a d'assignations secours")
            return solution[0], 0
        
        centre_problematique = max(distances_B_par_centre.keys(), 
                                  key=lambda c: distances_B_par_centre[c])
        distance_B_max = distances_B_par_centre[centre_problematique]
        
        print(f"    Centre problématique identifié: {centre_problematique} "
              f"(distance B max: {distance_B_max:.1f})")
        
        return centre_problematique, distance_B_max

   # REMPLACER votre méthode repositioning_intelligent() dans localsearchstrat.py

    def voisinage_rapprochement_geographique(self, solution, cout_actuel):
        """N1: Repositioning par rapprochement géographique"""
        print("      Exploration voisinage rapprochement géographique...")
    
    # Identifier centre problématique
        centre_problematique, distance_B_max = self.identifier_centre_problematique(solution)
    
        if distance_B_max == 0:
           print("       ❌ Aucun centre problématique identifié")
           return solution, cout_actuel, False
    
    # Votre logique existante strategy_rapprochement_geographique_optimized
        return self.strategy_rapprochement_geographique_optimized(solution, centre_problematique, cout_actuel)
        
        
    def voisinage_zones_conflit(self, solution, cout_actuel):
        """N2: Repositioning vers zones de moindre conflit"""
        print("      Exploration voisinage zones de conflit...")
    
    # Identifier centre problématique
        centre_problematique, distance_B_max = self.identifier_centre_problematique(solution)
    
        if distance_B_max == 0:
            print("       ❌ Aucun centre problématique identifié")
            return solution, cout_actuel, False
    
    # Votre logique existante strategy_zones_conflict_optimized
        return self.strategy_zones_conflict_optimized(solution, centre_problematique, cout_actuel)
    
    def voisinage_destruction_reconstruction(self, solution, cout_actuel):
        """N3: Destruction-reconstruction biaisée"""
        print("      Exploration voisinage destruction-reconstruction...")
    
        result = self.evaluate_solution(solution)
        if not result['feasible']:
            return solution, cout_actuel, False
    
        unmapped_w = result['backup_assignments']
    
    # Votre logique existante strategy_destruction_biaisee_tuteur
        return self.strategy_destruction_biaisee_tuteur(solution, cout_actuel, unmapped_w)
    
    
    def strategy_rapprochement_geographique_optimized(self, solution, centre_problematique, cout_actuel):
        """Stratégie A optimisée avec calculs batch (VOTRE LOGIQUE + OPTIMISATIONS)"""
        print("      Stratégie A: Rapprochement géographique (optimisé)")
    
        result = self.evaluate_solution(solution)
        unmapped_w = result['backup_assignments']
    
        clients_secours = []
        centre_idx = centre_problematique
    
        for s in range(unmapped_w.shape[0]):
            for j in range(unmapped_w.shape[2]):
                if unmapped_w[s, centre_idx, j] > 0.5:
                    clients_secours.append(j)
    
        if not clients_secours:
            print("       ❌ Pas de clients secours identifiés")
            return solution, cout_actuel, False
    
        print(f"        Clients secours du centre {centre_problematique}: {clients_secours}")
    
        distances_clients = [(j, self.distances[j][centre_problematique]) for j in clients_secours]
        distances_clients.sort(key=lambda x: x[1], reverse=True)
    
        nb_clients_critiques = min(25, max(1, len(distances_clients) // 2))
        clients_critiques = [x[0] for x in distances_clients[:nb_clients_critiques]]
    
        print(f"       Clients critiques (30% plus éloignés): {clients_critiques}")
    
        candidats = self.get_candidats_proches_centroide_optimized(clients_critiques, solution)
    
        print(f"        Candidats proches centroïde  {len(candidats)} disponibles")
    
        for i, candidat in enumerate(candidats[:15]):
            if candidat == centre_problematique or candidat in solution:
                continue
            
            if self.stratumCenter[candidat][0] != 1:
                continue
        
            print(f"        Test {i+1}/10: {centre_problematique}→{candidat}", end=" ")
        
            nouvelle_solution = solution.copy()
            nouvelle_solution[solution.index(centre_problematique)] = candidat
        
            result = self.evaluate_solution(nouvelle_solution)
        
            if result['feasible'] and result['objective_value'] < cout_actuel:
                print(f"✅ SUCCÈS!")
                print(f"       ✅ Amélioration géographique: {centre_problematique}→{candidat}, "
                      f"coût: {cout_actuel:.1f} → {result['objective_value']:.1f}")
                return nouvelle_solution, result['objective_value'], True
            else:
                if result['feasible']:
                    print(f"❌ (coût: {result['objective_value']:.1f})")
                else:
                    print(f"❌ (infaisable)")
    
        print("       ❌ Aucune amélioration géographique trouvée")
        return solution, cout_actuel, False

    def strategy_zones_conflict_optimized(self, solution, centre_problematique, cout_actuel):
        """Stratégie B optimisée - Plus de candidats testés"""
        print("    Stratégie B: Éviter les zones de conflit (optimisé)")
    
        autres_centres = [c for c in solution if c != centre_problematique]
        print(f" Autres centres à éviter: {autres_centres}")
    
        candidats_neutres = []
        for candidat in range(self.n):
            if candidat in solution or self.stratumCenter[candidat][0] != 1:
               continue
        
            distances_aux_autres = [self.distances[candidat][autre] for autre in autres_centres]
            distance_min_autres = min(distances_aux_autres) if distances_aux_autres else 0
        
        # AMÉLIORATION: Seuil réduit pour plus de candidats
            seuil_separation = 10  # Réduit de 20 → 15
            if distance_min_autres > seuil_separation:
                candidats_neutres.append((candidat, distance_min_autres))
                print(f"   Zone neutre {candidat}: séparation min = {distance_min_autres:.1f}")
       
        if not candidats_neutres:
            print(f"       ❌ Aucune zone neutre trouvée (seuil séparation = {seuil_separation})")
            return solution, cout_actuel, False
    
        candidats_neutres.sort(key=lambda x: x[1], reverse=True)
        print(f"        Top zones neutres: {[(c, f'{d:.1f}') for c, d in candidats_neutres[:10]]}")
    
    # AMÉLIORATION 1: Tester 6 candidats au lieu de 3
        for i, (candidat, separation) in enumerate(candidats_neutres[:15]):  # ← Plus de tests mais modéré
            print(f"       Test {i+1}/10: {centre_problematique}→{candidat} (séparation: {separation:.1f})", end=" ")
        
            nouvelle_solution = solution.copy()
            nouvelle_solution[solution.index(centre_problematique)] = candidat
        
            result = self.evaluate_solution(nouvelle_solution)
        
            if result['feasible'] and result['objective_value'] < cout_actuel:
                print(f"✅ SUCCÈS!")
                print(f"       ✅ Amélioration zone neutre: {centre_problematique}→{candidat}, "
                     f"coût: {cout_actuel:.1f} → {result['objective_value']:.1f}")
                return nouvelle_solution, result['objective_value'], True
            else:
                if result['feasible']:
                    print(f"❌ (coût: {result['objective_value']:.1f})")
                else:
                    print(f"❌ (infaisable)")
    
        print("       ❌ Aucune amélioration en zones neutres")
        return solution, cout_actuel, False
    def get_candidats_proches_centroide_optimized(self, clients_critiques, solution):
        """Calcul centroïde optimisé avec Numba (VOTRE LOGIQUE + OPTIMISATION)"""
        if not clients_critiques:
            return []
    
        clients_array = np.array(clients_critiques, dtype=np.int32)
        candidats_distances = []
    
        for candidat in range(self.n):
            if candidat in solution or self.stratumCenter[candidat][0] != 1:
                continue
        
            distance_moyenne = calculer_distances_moyennes_numba(
                self.distances_np, clients_array, candidat
            )
            candidats_distances.append((candidat, distance_moyenne))
    
        candidats_distances.sort(key=lambda x: x[1])
        candidats_ordonnes = [c[0] for c in candidats_distances]
        
        if self.verbose:
            print(f"       Classement par proximité au centroïde: {candidats_ordonnes}")
    
        return candidats_ordonnes

    
    
    # def voisinage_swap_silencieux(self, solution, cout_actuel):
    #     """N2: Swap sans affichage pour fallback (VOTRE CODE)"""
    #     for i in range(len(solution)):
    #         for j in range(i + 1, len(solution)):
    #             centre_i = solution[i]
    #             centre_j = solution[j]
                
    #             nouvelle_solution = solution.copy()
    #             nouvelle_solution[i] = centre_j
    #             nouvelle_solution[j] = centre_i
                
    #             result = self.evaluate_solution(nouvelle_solution)
                
    #             if result['feasible'] and result['objective_value'] < cout_actuel:
    #                 return nouvelle_solution, result['objective_value'], True
        
    #     return solution, cout_actuel, False
    
    def recherche_locale_vnd_intelligent_optimized(self, solution_initiale, max_iterations_pbs=5):
        """Version optimisée du VND intelligent (VOTRE LOGIQUE + CACHE)"""
        solution_courante = solution_initiale.copy()
        result = self.evaluate_solution(solution_courante)
        cout_courant = result['objective_value']

        print(f" VND intelligent optimisé - Solution initiale: {solution_courante}")
        print(f"   Coût initial: {cout_courant}")

        amelioration_globale = True
        iteration = 0
        max_iterations = max_iterations_pbs

        while amelioration_globale and iteration < max_iterations:
            amelioration_globale = False
            iteration += 1
        
            print(f"\n--- Itération VND Intelligent {iteration} ---")
        
            print(" Phase N1: Repositioning Intelligent")
            solution_courante, cout_courant, amelioration_n1 = self.repositioning_intelligent(
                solution_courante, cout_courant
            )
        
            if amelioration_n1:
                print(f"   ✅ Amélioration N1 Intelligent: nouveau coût = {cout_courant}")
                amelioration_globale = True
                continue
        
            
        print(f"\n VND Intelligent optimisé terminé après {iteration} itérations")
        print(f"   Solution finale: {solution_courante}")
        print(f"   Coût final: {cout_courant}")
        
        # Afficher statistiques du cache
        stats = self.get_cache_stats()
        print(f"📊 Cache stats: {stats['hit_rate_percent']:.1f}% hits ({stats['cache_hits']}/{stats['total_evaluations']})")
        print(f"   Taille cache: {stats['cache_size']} solutions mémorisées")

        return solution_courante, cout_courant
    
    
    # AJOUTER ces méthodes dans votre classe StratifiedLocalSearch dans localsearchstrat.py

    
    def prepare_for_parallel(self):
        """Prépare l'objet pour sérialisation parallèle"""
    # Vider les caches non-sérialisables
        self.evaluation_cache.clear()
    
    # Supprimer références Gurobi si elles existent
        if hasattr(self, 'gurobi_model'):
           delattr(self, 'gurobi_model')
    
        return self

    def create_clean_for_parallel(instance_data):
        """Crée une instance propre pour parallélisme"""
        ls = StratifiedLocalSearch(instance_data, verbose=False)
        ls.evaluation_cache = {}  # Cache vide
        return ls
    
    def identifier_centres_distance_B_max(self, solution: List[int], unmapped_w) -> List[int]:
        """Identifie les centres qui causent la distance B maximale"""
    
    # Calculer la distance B de chaque centre
        distances_B_par_centre = {}
    
        for centre in solution:
            max_distance_B = 0.0
        
        # Parcourir les assignations de secours pour ce centre
            for s in range(unmapped_w.shape[0]):
                for j in range(unmapped_w.shape[2]):
                    if unmapped_w[s, centre, j] > 0.5:  # Client j assigné en secours au centre
                         distance_secours = self.distances[j][centre]
                         max_distance_B = max(max_distance_B, distance_secours)
        
            distances_B_par_centre[centre] = max_distance_B
        
            if self.verbose:
                print(f"      Centre {centre}: distance B max = {max_distance_B:.1f}")
    
    # Trouver la distance B maximale globale
        B_max_global = max(distances_B_par_centre.values())
    
    # Centres qui atteignent cette distance B max
        centres_B_max = [centre for centre, dist_B in distances_B_par_centre.items() 
                          if abs(dist_B - B_max_global) < 0.1]  # Tolérance numérique
    
        print(f"       Distance B max globale: {B_max_global:.1f}")
        print(f"       Centres causant B max: {centres_B_max}")
    
        return centres_B_max
    
    def selection_ponderee_distances_secours(self, solution: List[int], unmapped_w) -> int:
        """Sélection pondérée basée sur distribution des distances de secours (Méthode tuteur)"""
    
        print(f"       Sélection pondérée par distances de secours")
    
    # Construire distribution des distances pour chaque centre
        distribution_centres = {}
    
        for centre in solution:
            distances_secours = []
        
        # Collecter toutes les distances de secours de ce centre
            for s in range(unmapped_w.shape[0]):
                for j in range(unmapped_w.shape[2]):
                    if unmapped_w[s, centre, j] > 0.5:
                        distance = self.distances[j][centre]
                        distances_secours.append(distance)
        
        # Somme des distances = poids pour le tirage
            if distances_secours:
                poids_centre = sum(distances_secours)
                distribution_centres[centre] = poids_centre
            
                if self.verbose:
                    print(f"         Centre {centre}: {len(distances_secours)} clients secours, "
                      f"poids = {poids_centre:.1f}")
            else:
                distribution_centres[centre] = 0.0
    
    # Tirage pondéré selon la méthode du tuteur
        total_poids = sum(distribution_centres.values())
    
        if total_poids == 0:
        # Fallback: choix aléatoire
            return random.choice(solution)
    
    # Tirage aléatoire pondéré
        r = random.random() * total_poids
        cumul = 0.0
    
        for centre, poids in distribution_centres.items():
            cumul += poids
            if r <= cumul:
                 print(f"         → Centre sélectionné: {centre} (r={r:.1f}, cumul={cumul:.1f})")
                 return centre
    
    # Fallback
        return max(distribution_centres.keys(), key=lambda c: distribution_centres[c])
   
          
    def strategy_destruction_biaisee_tuteur(self, solution: List[int], cout_actuel: float, unmapped_w) -> Tuple[List[int], float, bool]:
        """Stratégie C : Destruction biaisée selon méthode tuteur"""
        print("    🎯 Stratégie C: Destruction biaisée (Méthode tuteur)")
    
    # Étape 1: Identifier centres causant B max
        centres_B_max = self.identifier_centres_distance_B_max(solution, unmapped_w)
    
        if not centres_B_max:
            print("       ❌ Aucun centre B max identifié")
            return solution, cout_actuel, False
    
    # Étape 2: Sélection selon méthode tuteur
        if len(centres_B_max) > 1:
        # Plusieurs centres dans B max → choix aléatoire parmi eux
            centre_a_detruire = random.choice(centres_B_max)
            print(f"       Méthode: Choix aléatoire parmi B max → Centre {centre_a_detruire}")
        else:
        # Un seul centre B max, mais on applique la distribution pondérée
        # pour les autres centres (diversification)
            autres_centres = [c for c in solution if c not in centres_B_max]
        
            if autres_centres:
            # Appliquer distribution pondérée sur les autres centres
                centre_a_detruire = self.selection_ponderee_distances_secours(autres_centres, unmapped_w)
                print(f"       Méthode: Distribution pondérée → Centre {centre_a_detruire}")
            else:
                centre_a_detruire = centres_B_max[0]
                print(f"       Méthode: Seul centre B max → Centre {centre_a_detruire}")
    
    # Étape 3: Destruction progressive (1, puis 2, puis 3...)
        return self.destruction_reconstruction_progressive_tuteur(solution, centre_a_detruire, cout_actuel, unmapped_w)
    
    def destruction_reconstruction_progressive_tuteur(self, solution: List[int], premier_centre: int, cout_actuel: float, unmapped_w) -> Tuple[List[int], float, bool]:
        """Destruction progressive selon méthode tuteur : 1, puis 2, puis 3 centres..."""
    
        print(f"         Destruction progressive à partir du centre {premier_centre}")
    
    # Calculer intensités progressives - CORRIGÉ pour garantir au moins 2 essais
        pourcentage_destruction = 0.50  # 50% pour destruction plus agressive
        max_destruction = max(2, int(pourcentage_destruction * len(solution)))
        # max_destruction = min(3, max(2, len(solution) // 2))  # Au moins 2, max 3
        print(f"         Intensités à tester: 1 à {max_destruction} centre(s) ({int(pourcentage_destruction*100)}% de {len(solution)} centres)")
        # print(f"         Intensités à tester: 1 à {max_destruction} centre(s)")
    
    # Essayer destruction progressive - TOUJOURS depuis solution originale
        for nb_centres_a_detruire in range(1, max_destruction + 1):
            print(f"         🔨 Essai {nb_centres_a_detruire}: Destruction de {nb_centres_a_detruire} centre(s)")
        
        # Sélectionner les centres à détruire depuis solution ORIGINALE
            if nb_centres_a_detruire == 1:
                centres_a_detruire = [premier_centre]
            else:
                centres_a_detruire = self.selectionner_centres_destruction_progressive(
                solution, premier_centre, nb_centres_a_detruire, unmapped_w
                )
        
            print(f"           Centres à détruire: {centres_a_detruire}")
        
        # Phase destruction depuis solution ORIGINALE
            solution_partielle = [c for c in solution if c not in centres_a_detruire]
            print(f"           Solution après destruction: {solution_partielle}")
        
        # Phase reconstruction
            nouvelle_solution = self.reconstruction_intelligente_tuteur(
            solution_partielle, centres_a_detruire, nb_centres_a_detruire
            )
        
            print(f"           Solution après reconstruction: {nouvelle_solution}")
        
        # Évaluation
            if len(nouvelle_solution) == len(solution):
                result = self.evaluate_solution(nouvelle_solution)
            
                if result['feasible'] and result['objective_value'] < cout_actuel:
                    amelioration = cout_actuel - result['objective_value']
                    print(f"           ✅ AMÉLIORATION ! {cout_actuel:.1f} → {result['objective_value']:.1f} ({amelioration:+.1f})")
                    return nouvelle_solution, result['objective_value'], True
                else:
                    if result['feasible']:
                        print(f"           ❌ Pas d'amélioration (coût: {result['objective_value']:.1f})")
                    else:
                        print(f"           ❌ Solution non faisable")
            else:
                print(f"           ❌ Reconstruction incomplète ({len(nouvelle_solution)}/{len(solution)})")
        
            print(f"           → Retour solution originale pour essai suivant...")
    
        print(f"         ❌ Aucune amélioration avec destruction progressive")
        return solution, cout_actuel, False

    def selectionner_centres_destruction_progressive(self, solution: List[int], premier_centre: int, nb_total: int, unmapped_w) -> List[int]:
        """Sélectionne les centres supplémentaires selon la méthode tuteur"""
    
        centres_selectionnes = [premier_centre]
        candidats_restants = [c for c in solution if c != premier_centre]
    
        print(f"             Sélection de {nb_total-1} centre(s) supplémentaire(s)")
    
    # Pour chaque centre supplémentaire à sélectionner
        for i in range(nb_total - 1):
            if not candidats_restants:
                break
        
            print(f"             Centre supplémentaire {i+1}/{nb_total-1}")
        
        # Vérifier s'il reste des centres dans B (distance B élevée)
            centres_B_restants = self.identifier_centres_B_dans_candidats(candidats_restants, unmapped_w)
        
            if centres_B_restants:
            # Méthode tuteur : "s'il reste des centres dans B, on reprend dans cet ensemble"
               centre_choisi = random.choice(centres_B_restants)
               print(f"               Choix dans centres B restants: {centre_choisi}")
            else:
            # Méthode tuteur : "distribution selon distance au centre de secours"
                centre_choisi = self.selection_ponderee_distances_secours_candidats(candidats_restants, unmapped_w)
                print(f"               Choix par distribution pondérée: {centre_choisi}")
        
            centres_selectionnes.append(centre_choisi)
            candidats_restants.remove(centre_choisi)
    
        return centres_selectionnes


    def identifier_centres_B_dans_candidats(self, candidats: List[int], unmapped_w) -> List[int]:
        """Identifie les centres avec distances B élevées parmi les candidats"""
    
        distances_B_candidats = {}
    
        for centre in candidats:
            max_distance_B = 0.0
        
            for s in range(unmapped_w.shape[0]):
                for j in range(unmapped_w.shape[2]):
                    if unmapped_w[s, centre, j] > 0.5:
                        distance = self.distances[j][centre]
                        max_distance_B = max(max_distance_B, distance)
        
            distances_B_candidats[centre] = max_distance_B
    
        if not distances_B_candidats:
            return []
    
    # Critère : centres avec distance B > 80% du max
        max_B = max(distances_B_candidats.values())
        seuil_B = 0.8 * max_B
    
        centres_B = [centre for centre, dist_B in distances_B_candidats.items() 
                    if dist_B >= seuil_B]
    
        return centres_B

    def selection_ponderee_distances_secours_candidats(self, candidats: List[int], unmapped_w) -> int:
        """Version de la sélection pondérée limitée aux candidats"""
    
        if len(candidats) == 1:
            return candidats[0]
    
    # Réutiliser la logique existante mais sur les candidats seulement
        distribution_centres = {}
    
        for centre in candidats:
            distances_secours = []
        
            for s in range(unmapped_w.shape[0]):
                for j in range(unmapped_w.shape[2]):
                    if unmapped_w[s, centre, j] > 0.5:
                        distance = self.distances[j][centre]
                        distances_secours.append(distance)
        
            if distances_secours:
                poids_centre = sum(distances_secours)
                distribution_centres[centre] = poids_centre
            else:
                distribution_centres[centre] = 1.0  # Poids minimal
    
    # Tirage pondéré
        total_poids = sum(distribution_centres.values())
        r = random.random() * total_poids
        cumul = 0.0
    
        for centre, poids in distribution_centres.items():
            cumul += poids
            if r <= cumul:
                return centre
    
        return candidats[0]  # Fallback

    def reconstruction_intelligente_tuteur(self, solution_partielle: List[int], centres_detruits: List[int], nb_a_ajouter: int) -> List[int]:
        """Reconstruction avec votre ConstructionIntelligente existante"""
    
        print(f"             Reconstruction de {nb_a_ajouter} centre(s)")
        print(f"             Éviter centres détruits: {centres_detruits}")
        print(f"             Solution partielle: {solution_partielle}")
    

    
    # Préparer données dans le format de votre classe
        construction_data = {
            'distances': self.distances,
            'num_nodes': self.n,
            'num_centers': len(solution_partielle) + nb_a_ajouter,  # Taille finale souhaitée
            'capacities': self.capacity,
            'stratum_center': self.stratumCenter,
            'num_strata': 1
        }
    
        print(f"             ✅ Données construction préparées")
    
    # Créer le constructeur
        constructor = ConstructionIntelligente(construction_data)
        print(f"             ✅ Constructeur créé")
    
    # Construction contrainte avec exclusions
        centres_places = solution_partielle.copy()
        centres_interdits = set(solution_partielle + centres_detruits)
    
        print(f"             Centres interdits: {centres_interdits}")
    
    # Ajouter les centres manquants un par un
        for i in range(nb_a_ajouter):
            print(f"             Ajout centre {i+1}/{nb_a_ajouter}")
        
        # Candidats valides selon votre logique
            candidats_restants = []
            for j in range(constructor.n):
                if (j not in centres_interdits and 
                    constructor.stratum_center[j][0] == 1):  # Votre contrainte strate
                    candidats_restants.append(j)
        
            print(f"             Candidats valides: {len(candidats_restants)}")
        
        # Utiliser VOTRE méthode de calcul scores
            scores_gamma = constructor.calculer_scores_batch(candidats_restants, centres_places)
        
        # Utiliser VOTRE RCL + sélection biaisée
            #from src.algorithms.construction import construire_rcl_optimized, selection_biaisee_optimized
        
            rcl = construire_rcl_optimized(scores_gamma, alpha=0.3)
            centre_choisi = selection_biaisee_optimized(rcl, scores_gamma)
        
        # Ajouter le centre choisi
            centres_places.append(centre_choisi)
            centres_interdits.add(centre_choisi)
        
            print(f"             Centre {i+1} ajouté: {centre_choisi}")
    
        print(f"             ✅ Reconstruction terminée: {centres_places}")
        return centres_places
    
    def reconstruction_avec_contraintes(self, constructor, solution_partielle: List[int], centres_a_eviter: set, nb_a_ajouter: int) -> List[int]:
        """Reconstruction en évitant les centres interdits"""
    
        centres_places = solution_partielle.copy()
    
    # Ajouter les centres manquants un par un avec votre logique
        for i in range(nb_a_ajouter):
            print(f"               Ajout centre {i+1}/{nb_a_ajouter}")
        
        # Candidats valides : ni détruits, ni déjà placés, ni invalides
            candidats_valides = []
            for j in range(constructor.n):
                if (j not in centres_a_eviter and                    # Pas détruit
                    j not in centres_places and                      # Pas déjà placé  
                    constructor.stratum_center[j][0] == 1):          # Contrainte strate
                    candidats_valides.append(j)
        
            if not candidats_valides:
                print(f"               ⚠️ Plus de candidats valides !")
                break
        
            print(f"               Candidats disponibles: {len(candidats_valides)}")
        
        # UTILISER VOTRE LOGIQUE EXISTANTE
            scores_gamma = constructor.calculer_scores_batch(candidats_valides, centres_places)
        
            if not scores_gamma:
                print(f"               ⚠️ Aucun score calculé")
                break
        
        # RCL + sélection biaisée (VOTRE MÉTHODE)
            rcl = constructor.construire_rcl_optimized(scores_gamma, alpha=0.3)
        
            if rcl:
                centre_choisi = constructor.selection_biaisee_optimized(rcl, scores_gamma)
                centres_places.append(centre_choisi)
                centres_a_eviter.add(centre_choisi)  # Éviter pour prochains tours
                print(f"               Centre ajouté: {centre_choisi}")
            else:
            # Fallback : meilleur score
                centre_choisi = max(candidats_valides, key=lambda x: scores_gamma.get(x, 0))
                centres_places.append(centre_choisi)
                centres_a_eviter.add(centre_choisi)
                print(f"               Centre ajouté (fallback): {centre_choisi}")
    
        return centres_places


def test_optimizations():
    """Fonction de test pour valider les optimisations"""
    print("🧪 Test des optimisations:")
    
    # Exemple de données de test (vous devrez adapter à votre format)
    instance_data_test = {
        'n': 20,
        'p': 4,
        'nbS': 1,
        'distances': [[random.randint(1, 50) for _ in range(20)] for _ in range(20)],
        'capacity': [100] * 20,
        'demand': [10] * 20,
        'stratum': [0] * 20,
        'stratumCenter': [[1] for _ in range(20)],
        'alpha': 0.5
    }
    
    # Test avec cache
    evaluator = StratifiedLocalSearch(instance_data_test, verbose=True)
    
    # Test de construction
    solution = evaluator.intelligent_construction()
    print(f"Solution construite: {solution}")
    
    # Test du cache avec la même solution
    result1 = evaluator.evaluate_solution(solution)
    result2 = evaluator.evaluate_solution(solution)  # Devrait être un cache hit
    
    stats = evaluator.get_cache_stats()
    print(f"Stats cache après 2 évaluations identiques: {stats}")
    
    print("✅ Tests terminés!")

# ===== EXEMPLE D'UTILISATION =====

if __name__ == "__main__":
    # Exemple d'utilisation avec vos données
    print("🚀 Lancement de la recherche locale optimisée")
    
    # Vos données d'instance ici
    # instance_data = {...}
    
    # evaluator = StratifiedLocalSearch(instance_data, verbose=True)
    # solution_initiale = evaluator.intelligent_construction()
    # solution_finale, cout_final = evaluator.recherche_locale_vnd_intelligent(solution_initiale)
    
    # Stats finales
    # stats = evaluator.get_cache_stats()
    # print(f"\n📊 STATS FINALES:")
    # print(f"   Cache efficace à {stats['hit_rate_percent']:.1f}%")
    # print(f"   {stats['cache_misses']} appels Gurobi évités grâce au cache!")
    
    test_optimizations()