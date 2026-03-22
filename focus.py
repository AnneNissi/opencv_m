import cv2
import time

# --- ÉTAPE 1 : Charger les détecteurs ---
detecteur_visage = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
detecteur_yeux = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# --- ÉTAPE 2 : Ouvrir la webcam ---
webcam = cv2.VideoCapture(0)

# --- ÉTAPE 3 : Variables de suivi ---
etat = "CONCENTRÉ"
temps_distrait = None
temps_absent = None

# --- ÉTAPE 4 : Boucle principale ---
while True:

    succes, frame = webcam.read()
    if not succes:
        print(" Impossible de lire la webcam")
        break

    # Convertir en gris
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Détecter les visages
    visages = detecteur_visage.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5)

    if len(visages) == 0:
        # Aucun visage détecté
        if temps_absent is None:
            temps_absent = time.time()
        elif time.time() - temps_absent > 5:
            etat = "ABSENT"
        temps_distrait = None

    else:
        temps_absent = None

        yeux_detectes = False

        for (x, y, w, h) in visages:
            # Dessiner rectangle autour du visage
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            # Zone du visage uniquement
            zone_visage = gris[y:y+h, x:x+w]
            zone_visage_couleur = frame[y:y+h, x:x+w]

            # Détecter les yeux dans le visage
            yeux = detecteur_yeux.detectMultiScale(zone_visage, scaleFactor=1.1, minNeighbors=5)

            for (ex, ey, ew, eh) in yeux:
                cv2.rectangle(zone_visage_couleur, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
                yeux_detectes = True

        # Mettre à jour l'état selon les yeux
        if yeux_detectes:
            etat = "CONCENTRÉ"
            temps_distrait = None
        else:
            if temps_distrait is None:
                temps_distrait = time.time()
            elif time.time() - temps_distrait > 2:
                etat = "DISTRAIT"

    # --- ÉTAPE 5 : Afficher le message selon l'état ---
    if etat == "CONCENTRÉ":
        couleur = (0, 255, 0)
        message = "Bon travail "
    elif etat == "DISTRAIT":
        couleur = (0, 165, 255)
        message = "Reviens travailler "
    else:
        couleur = (0, 0, 255)
        message = "Pause détectée... 💤"

    cv2.putText(frame, message, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, couleur, 2)
    cv2.putText(frame, f"Etat: {etat}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, couleur, 2)

    cv2.imshow('Focus Tracker', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

webcam.release()
cv2.destroyAllWindows()