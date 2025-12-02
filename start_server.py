#!/usr/bin/env python
"""
Script de démarrage du serveur Web de détection de deepfakes
Démarre le serveur Flask sur http://127.0.0.1:5000
"""

import sys
import subprocess
from pathlib import Path

def main():
    """Démarre le serveur web"""
    print("=" * 60)
    print("🎬 TESTEUR DE DEEPFAKES - SERVEUR WEB")
    print("=" * 60)
    print()
    print("📋 INFORMATIONS DE CONNEXION:")
    print("   URL: http://127.0.0.1:5000")
    print()
    print("👤 IDENTIFIANTS DE TEST:")
    print("   Utilisateur: tester")
    print("   Mot de passe: password")
    print()
    print("   Utilisateur: admin")
    print("   Mot de passe: admin")
    print()
    print("=" * 60)
    print()
    
    # Run Flask app
    try:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).parent / 'web_server.py')],
            cwd=Path(__file__).parent
        )
        sys.exit(result.returncode)
    except KeyboardInterrupt:
        print("\n\n✅ Serveur arrêté.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
