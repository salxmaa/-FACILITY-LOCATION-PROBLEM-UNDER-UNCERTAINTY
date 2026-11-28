# -FACILITY-LOCATION-PROBLEM-UNDER-UNCERTAINTY
Projet universitaire (Mathématiques appliquées) : modèle d'optimisation qui décide quels entrepôts ouvrir avant de connaître la demande, puis comment répartir les flux vers les zones clients selon le scénario de demande qui se réalise avec les données imaginaires

Problème

Une entreprise doit choisir parmi 4 sites candidats ceux qu'elle ouvre, alors que la demande quotidienne est incertaine :

Étape 1 (« here-and-now ») : décider quels entrepôts ouvrir (variables binaires). Cette décision est prise une seule fois, avant d'observer la demande.
Étape 2 (« wait-and-see ») : pour chaque scénario de demande, décider combien d'unités expédier de chaque entrepôt ouvert vers chaque zone client.
Modèle

Minimiser le coût fixe d'ouverture plus le coût de transport espéré :

min   Σ_j f_j · y_j  +  Σ_s p_s · Σ_{i,j} c_ij · x_ijs

s.c.  Σ_j x_ijs ≥ d_is          ∀ i, s    (la demande est satisfaite dans chaque scénario)
      Σ_i x_ijs ≤ Q_j · y_j     ∀ j, s    (capacité, et pas d'envoi depuis un site fermé)
      y_j ∈ {0,1},  x_ijs ≥ 0
Symbole	Signification
j ∈ {0,…,3}	sites candidats
i ∈ {0,…,4}	zones clients
s	scénarios de demande (faible, moyenne, forte)
y_j	1 si le site j est ouvert
x_ijs	unités expédiées du site j vers la zone i dans le scénario s
f_j, Q_j, c_ij	coût d'ouverture, capacité, coût unitaire de transport
p_s, d_is	probabilité du scénario, demande de la zone i dans le scénario s
