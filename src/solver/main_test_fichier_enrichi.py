
import os
import sys
import argparse
import time


sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from src.utils.read_instance import lectureInstances
    print(" Import OK")
except ImportError as e:
    print(f" Erreur d'import: {e}")
    sys.exit(1)

def test_instance(filename: str):
    """Test de lecture d'une instance"""
    print(f" Test du fichier: {filename}")
    
    if not os.path.exists(filename):
        print(f"❌ Fichier non trouvé: {filename}")
        return False
    
    # Lecture de l'instance
    result = lectureInstances(filename)
    if result is None:
        print("❌ Échec de la lecture")
        return False
    
    nnodes, p, nbS, maxDist, distances, capacity, demand, stratum, stratumCenter, alpha = result
    
    # Affichage des informations essentielles
    print(f"Instance chargée:")
    print(f"   • Nœuds: {nnodes}, Centres: {p}, Strates: {nbS}")
    print(f"   • Distance max: {maxDist:.2f}")
    print(f"   • Matrices: distances{distances.shape}, capacity{capacity.shape}")
    print(f"   • Demand: {demand.shape}, stratum: {stratum.shape}")
    print(f"   • StratumCenter: {stratumCenter.shape}, alpha: {alpha.shape}")
    
    # Échantillon de données
    print(f"\nÉchantillon:")
    print(f"   • Capacités nœud 0: {capacity[0]}")
    print(f"   • Demandes nœud 0: {demand[0]}")
    print(f"   • Stratum nœud 0: {stratum[0]}")
    print(f"   • StratumCenter nœud 0: {stratumCenter[0]}")
    print(f"   • Alpha: {alpha}")
    
    return True

def main():
    parser = argparse.ArgumentParser(description="Test de lecture d'instance")
    parser.add_argument("instance_file", help="Fichier d'instance à tester")
    
    args = parser.parse_args()
    
    print(" TEST DE LECTURE D'INSTANCE")
    print("-" * 40)
    
    success = test_instance(args.instance_file)
    
    if success:
        print(" Test réussi !")
    else:
        print(" Test échoué")
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())