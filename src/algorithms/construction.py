import numpy as np
import random
import math
import os
import sys
import hashlib
from typing import List, Tuple, Dict
from numba import jit, njit

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# ===== NOUVELLES FONCTIONS NUMBA POUR CONSTRUCTION =====






@njit
def calculer_scores_construction_batch_numba(candidats_array, centres_places_array, 
                                           distances_matrix, capacity_matrix, 
                                           stratum_center_matrix):
    """Calcul batch optimisé des scores γ(j) pour la construction"""
    n_candidats = len(candidats_array)
    scores = np.zeros(n_candidats, dtype=np.float64)
    
    for i in range(n_candidats):
        candidat = candidats_array[i]
        
        # Score des services - SEULEMENT STRATE 0 (comme votre code)
        if stratum_center_matrix[candidat, 0] == 1:
            score_services = capacity_matrix[candidat, 0]
        else:
            score_services = 0.0
        
        # Distance de dispersion
        if len(centres_places_array) == 0:
            distance_dispersion = 1.0
        else:
            min_distance = 999999.0
            for j in range(len(centres_places_array)):
                centre = centres_places_array[j]
                distance = distances_matrix[candidat, centre]
                if distance < min_distance:
                    min_distance = distance
            distance_dispersion = min_distance
        
        # Score final γ(j)
        scores[i] = score_services * distance_dispersion
    
    return scores

@njit
def construire_rcl_construction_numba(scores_array, candidats_array, alpha):
    """Construction RCL optimisée pour la construction"""
    if len(scores_array) == 0:
        return np.array([0], dtype=np.int32)
    
    # Calculer γ_max et γ_min
    gamma_max = scores_array[0]
    gamma_min = scores_array[0]
    
    for i in range(len(scores_array)):
        if scores_array[i] > gamma_max:
            gamma_max = scores_array[i]
        if scores_array[i] < gamma_min:
            gamma_min = scores_array[i]
    
    # Seuil RCL
    seuil = gamma_max - alpha * (gamma_max - gamma_min)
    
    # Compter les candidats dans la RCL
    count = 0
    for i in range(len(scores_array)):
        if scores_array[i] >= seuil:
            count += 1
    
    if count == 0:
        return np.array([candidats_array[0]], dtype=np.int32)
    
    # Construire la RCL
    rcl_candidats = np.zeros(count, dtype=np.int32)
    idx = 0
    for i in range(len(scores_array)):
        if scores_array[i] >= seuil:
            rcl_candidats[idx] = candidats_array[i]
            idx += 1
    
    return rcl_candidats

@njit
def selection_biaisee_numba(rcl_array, scores_array, random_value):
    """Sélection biaisée optimisée avec Numba"""
    n = len(rcl_array)
    if n == 1:
        return rcl_array[0]
    
    # Trier par score décroissant
    indices_tries = np.argsort(-scores_array)
    
    # Calculer les biais
    biais = np.zeros(n, dtype=np.float64)
    for i in range(n):
        rang = i + 1
        biais[i] = math.exp(-rang)
    
    # Calculer les probabilités
    somme_biais = np.sum(biais)
    probabilites = biais / somme_biais
    
    # Sélection par roulette
    cumul = 0.0
    for i in range(n):
        cumul += probabilites[i]
        if random_value <= cumul:
            idx_selectionne = indices_tries[i]
            return rcl_array[idx_selectionne]
    
    return rcl_array[indices_tries[0]]

# ===== FONCTION ORIGINALE DE VOTRE CODE =====

def calculer_score_attractivite(candidat_j: int, centres_places: List[int], 
                                distances: np.ndarray, capacity: np.ndarray, 
                                stratum_center: np.ndarray) -> float:
    """
    VOTRE FONCTION ORIGINALE (inchangée)
    Calcule le score d'attractivité γ(j) pour un candidat
    LIMITATION : Seulement la première strate (strate 0)
    """
    # Score des services - SEULEMENT STRATE 0
    s = 0  # On ne considère que la première strate
    if stratum_center[candidat_j][s] == 1:  # Si j peut fournir service 0
        score_services = capacity[candidat_j][s]  # Sa capacité pour strate 0
    else:
        score_services = 0.0  # Ne peut pas fournir la strate 0
    
    print(f"    Candidat {candidat_j}: score_services (strate 0 seulement) = {score_services}")
    
    # Distance de dispersion
    if len(centres_places) == 0:
        distance_dispersion = 1.0
    else:
        distances_aux_centres = [distances[candidat_j][c] for c in centres_places]
        distance_dispersion = min(distances_aux_centres)
    
    print(f"    Candidat {candidat_j}: distance_dispersion = {distance_dispersion}")
    
    # Score final γ(j)
    gamma_j = score_services * distance_dispersion
    print(f"    Candidat {candidat_j}: γ(j) = {score_services} × {distance_dispersion} = {gamma_j}")
    
    return gamma_j

def construire_rcl(scores_gamma: Dict[int, float], alpha: float) -> List[int]:
    """
    VOTRE FONCTION ORIGINALE (inchangée)
    Construit la Restricted Candidate List (RCL) selon l'article
    """
    if not scores_gamma:
        return []
    
    # Calculer γ_max et γ_min
    gamma_max = max(scores_gamma.values())
    gamma_min = min(scores_gamma.values())
    
    # Seuil RCL : γ_max - α(γ_max - γ_min)
    seuil = gamma_max - alpha * (gamma_max - gamma_min)
    
    print(f"   γ_max = {gamma_max:.2f}, γ_min = {gamma_min:.2f}")
    print(f"   Seuil RCL (α={alpha}) = {seuil:.2f}")
    
    # Construire la RCL : candidats avec γ(j) ≥ seuil
    rcl = [candidat for candidat, gamma in scores_gamma.items() if gamma >= seuil]
    
    print(f"   Candidats RCL: {rcl}")
    
    return rcl

def selection_biaisee(rcl: List[int], scores_gamma: Dict[int, float]) -> int:
    """
    VOTRE FONCTION ORIGINALE (inchangée)
    Sélection biaisée avec probabilités exponentielles selon l'article
    """
    if len(rcl) == 1:
        return rcl[0]
    
    # 1. Classer les candidats de la RCL par score décroissant
    rcl_tries = sorted(rcl, key=lambda x: scores_gamma[x], reverse=True)
    
    # 2. Assigner les rangs (1 = meilleur, 2 = deuxième, etc.)
    rangs = {candidat: rang + 1 for rang, candidat in enumerate(rcl_tries)}
    
    print(f"   Rangs: {[(c, rangs[c], scores_gamma[c]) for c in rcl_tries[:3]]}")
    
    # 3. Calculer les fonctions de biais : b(r) = e^(-r)
    biais = {candidat: math.exp(-rangs[candidat]) for candidat in rcl}
    
    # 4. Calculer les probabilités : π(j) = b(r[j]) / Σb(r[k])
    somme_biais = sum(biais.values())
    probabilites = {candidat: biais[candidat] / somme_biais for candidat in rcl}
    
    print(f"   Probabilités: {[(c, f'{probabilites[c]:.3f}') for c in rcl_tries[:3]]}")
    
    # 5. Sélection selon les probabilités
    r = random.random()
    cumul = 0.0
    for candidat in rcl:
        cumul += probabilites[candidat]
        if r <= cumul:
            print(f"   Sélectionné: {candidat} (r={r:.3f})")
            return candidat
    
    # Fallback (ne devrait jamais arriver)
    return rcl[0] 

# ===== FONCTIONS ORIGINALES OPTIMISÉES =====

def construire_rcl_optimized(scores_gamma: Dict[int, float], alpha: float) -> List[int]:
    """Version optimisée de votre fonction construire_rcl avec Numba"""
    if not scores_gamma:
        return []
    
    # Conversion en arrays pour Numba
    candidats_array = np.array(list(scores_gamma.keys()), dtype=np.int32)
    scores_array = np.array(list(scores_gamma.values()), dtype=np.float64)
    
    # Utiliser la fonction Numba
    rcl_candidats = construire_rcl_construction_numba(scores_array, candidats_array, alpha)
    rcl = rcl_candidats.tolist()
    
    # Affichage comme votre code original
    gamma_max = max(scores_gamma.values())
    gamma_min = min(scores_gamma.values())
    seuil = gamma_max - alpha * (gamma_max - gamma_min)
    
    print(f"   γ_max = {gamma_max:.2f}, γ_min = {gamma_min:.2f}")
    print(f"   Seuil RCL (α={alpha}) = {seuil:.2f}")
    print(f"   Candidats RCL: {rcl}")
    
    return rcl

def selection_biaisee_optimized(rcl: List[int], scores_gamma: Dict[int, float]) -> int:
    """Version optimisée de votre sélection biaisée"""
    if len(rcl) == 1:
        return rcl[0]
    
    # Préparer les données pour Numba
    rcl_tries = sorted(rcl, key=lambda x: scores_gamma[x], reverse=True)
    rcl_array = np.array(rcl_tries, dtype=np.int32)
    scores_tries = np.array([scores_gamma[c] for c in rcl_tries], dtype=np.float64)
    
    # Affichage comme votre code original
    rangs = {candidat: rang + 1 for rang, candidat in enumerate(rcl_tries)}
    print(f"   Rangs: {[(c, rangs[c], scores_gamma[c]) for c in rcl_tries[:3]]}")
    
    # Calcul des probabilités pour affichage
    biais = {candidat: math.exp(-rangs[candidat]) for candidat in rcl}
    somme_biais = sum(biais.values())
    probabilites = {candidat: biais[candidat] / somme_biais for candidat in rcl}
    print(f"   Probabilités: {[(c, f'{probabilites[c]:.3f}') for c in rcl_tries[:3]]}")
    
    # Sélection optimisée avec Numba
    r = random.random()
    candidat_choisi = selection_biaisee_numba(rcl_array, scores_tries, r)
    
    print(f"   Sélectionné: {candidat_choisi} (r={r:.3f})")
    return candidat_choisi

def calculer_score_attractivite_optimized(candidat_j: int, centres_places: List[int], 
                                        distances_np: np.ndarray, capacity_np: np.ndarray, 
                                        stratum_center_np: np.ndarray) -> float:
    """Version optimisée de votre calcul de score avec arrays NumPy"""
    
    # Score des services - SEULEMENT STRATE 0 (votre logique exacte)
    s = 0
    if stratum_center_np[candidat_j, s] == 1:
        score_services = capacity_np[candidat_j, s]
    else:
        score_services = 0.0
    
    print(f"    Candidat {candidat_j}: score_services (strate 0 seulement) = {score_services}")
    
    # Distance de dispersion
    if len(centres_places) == 0:
        distance_dispersion = 1.0
    else:
        distances_aux_centres = [distances_np[candidat_j, c] for c in centres_places]
        distance_dispersion = min(distances_aux_centres)
    
    print(f"    Candidat {candidat_j}: distance_dispersion = {distance_dispersion}")
    
    # Score final γ(j)
    gamma_j = score_services * distance_dispersion
    print(f"    Candidat {candidat_j}: γ(j) = {score_services} × {distance_dispersion} = {gamma_j}")
    
    return gamma_j

# ===== CLASSE AVEC CACHE POUR CONSTRUCTION =====

class ConstructionIntelligente:
    """Construction intelligente avec cache et optimisations Numba"""
    
    def __init__(self, instance_data: Dict):
        # Données originales
        self.distances = instance_data['distances']
        self.n = instance_data['num_nodes']
        self.p = instance_data['num_centers']
        self.capacity = instance_data['capacities']
        self.stratum_center = instance_data['stratum_center']
        self.nbS = instance_data['num_strata']
        
        # Conversion en arrays NumPy pour optimisations
        self.distances_np = np.array(self.distances, dtype=np.float64)
        self.capacity_np = np.array(self.capacity, dtype=np.float64)
        self.stratum_center_np = np.array(self.stratum_center, dtype=np.int32)
        
        # Cache des scores
        self.score_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
    
    def _get_cache_key(self, candidat: int, centres_places: List[int]) -> str:
        """Clé unique pour le cache des scores"""
        centres_sorted = tuple(sorted(centres_places))
        return f"{candidat}_{centres_sorted}"
    
    def calculer_score_avec_cache(self, candidat: int, centres_places: List[int]) -> float:
        """Calcul de score avec cache"""
        cache_key = self._get_cache_key(candidat, centres_places)
        
        if cache_key in self.score_cache:
            self.cache_hits += 1
            return self.score_cache[cache_key]
        
        # Calcul du score
        self.cache_misses += 1
        score = calculer_score_attractivite_optimized(
            candidat, centres_places, 
            self.distances_np, self.capacity_np, self.stratum_center_np
        )
        
        # Mise en cache
        self.score_cache[cache_key] = score
        return score
    
    def calculer_scores_batch(self, candidats_restants: List[int], centres_places: List[int]) -> Dict[int, float]:
        """Calcul batch optimisé de tous les scores"""
        
        # Vérifier d'abord le cache
        scores_gamma = {}
        candidats_a_calculer = []
        
        for candidat in candidats_restants:
            cache_key = self._get_cache_key(candidat, centres_places)
            if cache_key in self.score_cache:
                scores_gamma[candidat] = self.score_cache[cache_key]
                self.cache_hits += 1
            else:
                candidats_a_calculer.append(candidat)
        
        # Calcul batch pour les candidats non cachés
        if candidats_a_calculer:
            self.cache_misses += len(candidats_a_calculer)
            
            candidats_array = np.array(candidats_a_calculer, dtype=np.int32)
            centres_array = np.array(centres_places, dtype=np.int32)
            
            scores_array = calculer_scores_construction_batch_numba(
                candidats_array, centres_array,
                self.distances_np, self.capacity_np, self.stratum_center_np
            )
            
            # Ajouter au cache et aux résultats
            for i, candidat in enumerate(candidats_a_calculer):
                score = float(scores_array[i])
                scores_gamma[candidat] = score
                
                cache_key = self._get_cache_key(candidat, centres_places)
                self.score_cache[cache_key] = score
        
        return scores_gamma
    
    def construire(self, alpha: float = 0.3, verbose: bool = True) -> List[int]:
        """Construction intelligente optimisée (VOTRE LOGIQUE PRÉSERVÉE)"""
        
        if verbose:
            print(f" Construction intelligente optimisée : n={self.n}, p={self.p}, strates={self.nbS} (UTILISE SEULEMENT STRATE 0)")
        
        centres_places = []
        
        # SÉLECTION DU PREMIER CENTRE (VOTRE CODE EXACT)
        if verbose:
            print(f"📍 Sélection du premier centre...")
        
        # Filtrer les candidats valides - SEULEMENT STRATE 0 (VOTRE LOGIQUE EXACTE)
        candidats_valides = []
        for j in range(self.n):
            if self.stratum_center[j][0] == 1:
                candidats_valides.append(j)
        
        if verbose:
            print(f"   Candidats valides (strate 0): {len(candidats_valides)}/{self.n} nœuds")
        
        # Sélection aléatoire du premier centre (VOTRE CODE EXACT)
        premier_centre = random.choice(candidats_valides)
        centres_places.append(premier_centre)
        if verbose:
            print(f"   ✅ Premier centre placé: {premier_centre}")
        
        # PLACEMENT DES CENTRES SUIVANTS (OPTIMISÉ)
        for i in range(1, self.p):
            if verbose:
                print(f"📍 Placement du centre {i+1}/{self.p}")
            
            # Candidats restants (VOTRE LOGIQUE EXACTE)
            candidats_restants = [j for j in candidats_valides if j not in centres_places]
            
            if not candidats_restants:
                if verbose:
                    print(f"❌ Plus de candidats disponibles !")
                break
            
            if verbose:
                print(f"   Candidats restants: {len(candidats_restants)}")
            
            # 1. CALCULER γ(j) avec optimisations batch et cache
            scores_gamma = self.calculer_scores_batch(candidats_restants, centres_places)
            
            # 2. CONSTRUIRE LA RCL (OPTIMISÉ)
            rcl = construire_rcl_optimized(scores_gamma, alpha)
            if verbose:
                print(f"   RCL: {len(rcl)} candidats dans la liste restreinte")
            
            # 3. SÉLECTION BIAISÉE (OPTIMISÉE)
            centre_choisi = selection_biaisee_optimized(rcl, scores_gamma)
            centres_places.append(centre_choisi)
            
            if verbose:
                print(f"   ✅ Centre {i+1} placé: {centre_choisi}")
        
        
        # AJOUTER ICI - AVANT LES STATS CACHE
            if verbose:
               print(f"\n✅ CONSTRUCTION TERMINÉE:")
               print(f"   Solution: {centres_places}")
               print(f"   Centres placés: {len(centres_places)}/{self.p}")
        
        # Vérification
            if len(centres_places) != self.p:
               print(f"   ❌ ERREUR: Manque {self.p - len(centres_places)} centre(s)")
            else:
               print(f"   ✓ Construction réussie")
        
        
        if verbose:
            # Statistiques du cache
            total_calcs = self.cache_hits + self.cache_misses
            hit_rate = (self.cache_hits / total_calcs * 100) if total_calcs > 0 else 0
            print(f"📊 Cache stats: {hit_rate:.1f}% hits ({self.cache_hits}/{total_calcs})")
        
        
        return centres_places
    
    def clear_cache(self):
        """Vider le cache (utile pour multiples constructions)"""
        self.score_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0
    
    def get_cache_stats(self) -> Dict:
        """Statistiques du cache"""
        total = self.cache_hits + self.cache_misses
        return {
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'total_calculations': total,
            'hit_rate_percent': (self.cache_hits / total * 100) if total > 0 else 0,
            'cache_size': len(self.score_cache)
        }

# ===== FONCTION WRAPPER COMPATIBLE AVEC VOTRE CODE =====

def construction_intelligente_optimized(instance_data: Dict, alpha: float = 0.3) -> List[int]:
    """Wrapper optimisé de votre fonction construction_intelligente"""
    constructor = ConstructionIntelligente(instance_data)
    return constructor.construire(alpha, verbose=True)

# ===== FONCTION ORIGINALE PRÉSERVÉE =====

def construction_intelligente_original(instance_data: Dict, alpha: float = 0.3) -> List[int]:
    """VOTRE FONCTION ORIGINALE (inchangée pour comparaison)"""
    
    distances = instance_data['distances']
    n = instance_data['num_nodes']
    p = instance_data['num_centers']
    capacity = instance_data['capacities']
    stratum_center = instance_data['stratum_center']
    nbS = instance_data['num_strata']
    
    print(f" Construction intelligente ORIGINALE : n={n}, p={p}, strates={nbS} (UTILISE SEULEMENT STRATE 0)")
    
    centres_places = []
    
    print(f"📍 Sélection du premier centre...")
    
    candidats_valides = []
    for j in range(n):
        if stratum_center[j][0] == 1:
            candidats_valides.append(j)
    
    print(f"   Candidats valides (strate 0): {len(candidats_valides)}/{n} nœuds")
    
    premier_centre = random.choice(candidats_valides)
    centres_places.append(premier_centre)
    print(f"   ✅ Premier centre placé: {premier_centre}")
    
    for i in range(1, p):
        print(f"📍 Placement du centre {i+1}/{p}")
        
        candidats_restants = [j for j in candidats_valides if j not in centres_places]
        
        if not candidats_restants:
            print(f"❌ Plus de candidats disponibles !")
            break
            
        print(f"   Candidats restants: {len(candidats_restants)}")
        
        scores_gamma = {}
        for candidat in candidats_restants:
            gamma_j = calculer_score_attractivite(candidat, centres_places, 
                                                 distances, capacity, stratum_center)
            scores_gamma[candidat] = gamma_j
        
        rcl = construire_rcl(scores_gamma, alpha)
        print(f"   RCL: {len(rcl)} candidats dans la liste restreinte")
        
        centre_choisi = selection_biaisee(rcl, scores_gamma)
        centres_places.append(centre_choisi)
        
        print(f"   ✅ Centre {i+1} placé: {centre_choisi}")
        
    return centres_places

# ===== FONCTIONS DE TEST ET BENCHMARK =====

import time

def test_performance_numba_pur():
    """Test performance Numba pur - 10 constructions"""
    print("⚡ TEST PERFORMANCE NUMBA PUR")
    print("=" * 40)
    
    try:
        from src.utils.read_instance import lectureInstances
    except ImportError as e:
        print(f"❌ Erreur d'import: {e}")
        return
    
    filename = "data/instancesSurcharges/alpha0_2/Pmed/pmed6_1.txt"
    
    if not os.path.exists(filename):
        print(f"❌ Fichier non trouvé: {filename}")
        return
        
    result = lectureInstances(filename)
    if result is None:
        print("❌ Impossible de charger l'instance")
        return
    
    nnodes, p, nbS, maxDist, distances, capacity, demand, stratum, stratumCenter, alpha_inst = result
    _ = maxDist, demand, stratum, alpha_inst
    
    instance_data = {
        'distances': distances,
        'num_nodes': nnodes,
        'num_centers': p,
        'capacities': capacity,
        'stratum_center': stratumCenter,
        'num_strata': 1
    }
    
    print(f"📊 Instance: n={nnodes}, p={p}")
    print(f"🔄 Test: 10 constructions Numba pur\n")
    
    # Créer le constructeur
    constructor = ConstructionIntelligente(instance_data)
    
    # Mesurer le temps
    start_time = time.time()
    solutions = []
    
    for i in range(10):
        print(f"   Construction {i+1}/10...", end=" ")
        construction_start = time.time()
        
        solution = constructor.construire(alpha=0.3, verbose=False)
        solutions.append(solution)
        
        construction_time = time.time() - construction_start
        print(f"✅ {construction_time:.3f}s")
    
    total_time = time.time() - start_time
    
    # Résultats
    print(f"\n📊 RÉSULTATS NUMBA PUR:")
    print(f"   Temps total: {total_time:.2f}s")
    print(f"   Temps moyen par construction: {total_time/10:.3f}s")
    print(f"   Solutions générées: {len(solutions)}")
    
    # Vérifier la diversité
    unique_solutions = set(tuple(sorted(sol)) for sol in solutions)
    print(f"   Solutions uniques: {len(unique_solutions)}/{len(solutions)}")
    print(f"   Performance: {10/total_time:.1f} constructions/seconde")
    
    # Exemple de solutions
    print(f"\n🎯 Exemples de solutions:")
    for i, sol in enumerate(solutions[:3]):
        print(f"   Solution {i+1}: {sol}")
    
    print(f"\n⚡ NUMBA PUR: Calcul batch ultra-rapide sans cache")
    return total_time

if __name__ == "__main__":
    test_performance_numba_pur()