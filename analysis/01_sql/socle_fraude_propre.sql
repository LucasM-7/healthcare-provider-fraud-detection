-- ============================================================
-- Détection de fraude santé - Healthcare Provider Fraud Detection
-- Construction de la table agrégée au niveau du prestataire (Provider)
-- SGBD : SQLite (client : DBeaver)
--   Partie I  : exploration, piège du fan-out, table de modélisation
--   Partie II : validation avant déploiement (dernière activité par prestataire)
-- ============================================================


-- ============================================================
-- PARTIE I : EXPLORATION ET TABLE DE MODÉLISATION
-- ============================================================

-- Aperçu de la table principale (1 ligne par prestataire, statut de fraude inclus)
SELECT * FROM Train LIMIT 10;

-- Granularité de chaque table : Train a une ligne par Provider (5410 = 5410),
-- alors que Train_Inpatientdata et Train_Outpatientdata ont plusieurs lignes
-- par Provider (plusieurs claims par prestataire). C'est ce qui dicte la
-- stratégie de jointure plus bas.
SELECT COUNT(*) AS nb_lignes_total,
       COUNT(DISTINCT Provider) AS nb_Provider_distinct
FROM Train;

SELECT COUNT(*) AS nb_lignes_total,
       COUNT(DISTINCT Provider) AS nb_Provider_distinct
FROM Train_Inpatientdata;

SELECT COUNT(*) AS nb_lignes_total,
       COUNT(DISTINCT Provider) AS nb_Provider_distinct
FROM Train_Outpatientdata;

-- Déséquilibre de classe : 506 fraudeurs sur 5410 prestataires (~9 %)
SELECT PotentialFraud, COUNT(Provider) AS nb_providers
FROM Train
GROUP BY PotentialFraud;

-- Volume d'hospitalisation par prestataire (une seule table détaillée
-- jointe ici, donc pas de risque de fan-out : INNER JOIN : seuls les
-- prestataires ayant au moins une hospitalisation apparaissent)
SELECT
    Train.Provider,
    PotentialFraud,
    COUNT(Train_Inpatientdata.ClaimID) AS nb_hospit
FROM Train
JOIN Train_Inpatientdata
    ON Train.Provider = Train_Inpatientdata.Provider
GROUP BY Train.Provider, PotentialFraud
LIMIT 10;

-- Montants ambulatoires par prestataire
SELECT Train.Provider, Train.PotentialFraud,
       SUM(Train_Outpatientdata.InscClaimAmtReimbursed) AS total_rembourse_outpatient
FROM Train
JOIN Train_Outpatientdata
    ON Train.Provider = Train_Outpatientdata.Provider
GROUP BY Train.Provider, Train.PotentialFraud
LIMIT 10;

-- Contrôle de cohérence sur les fraudeurs connus
SELECT Train.Provider, Train.PotentialFraud,
       SUM(Train_Outpatientdata.InscClaimAmtReimbursed) AS total_rembourse_outpatient
FROM Train
JOIN Train_Outpatientdata
    ON Train.Provider = Train_Outpatientdata.Provider
WHERE Train.PotentialFraud = 'Yes'
GROUP BY Train.Provider, Train.PotentialFraud
LIMIT 5;


-- ------------------------------------------------------------
-- NE PAS UTILISER - Piège du fan-out - Conservée à titre de contre-exemple
-- Joindre directement deux tables ayant chacune plusieurs lignes par
-- Provider (Train_Inpatientdata et Train_Outpatientdata) sans les agréger
-- au préalable provoque un produit local : chaque ligne inpatient d'un
-- prestataire rencontre chaque ligne outpatient de ce même prestataire.
-- Les SUM (et les COUNT sans DISTINCT) sont alors gonflés artificiellement.
-- Ici, COUNT(DISTINCT ClaimID) masque le problème pour nb_hospit, mais
-- total_outpatient, lui, est bien gonflé. Corrigée ci-dessous.
-- ------------------------------------------------------------
SELECT Train.Provider, Train.PotentialFraud,
       COUNT(DISTINCT Train_Inpatientdata.ClaimID) AS nb_hospit,
       SUM(Train_Outpatientdata.InscClaimAmtReimbursed) AS total_outpatient
FROM Train
LEFT JOIN Train_Inpatientdata
    ON Train.Provider = Train_Inpatientdata.Provider
LEFT JOIN Train_Outpatientdata
    ON Train.Provider = Train_Outpatientdata.Provider
GROUP BY Train.Provider, Train.PotentialFraud
LIMIT 10;


-- Correction : chaque table détaillée est agrégée séparément (une sous-
-- requête GROUP BY Provider par table) avant d'être jointe à Train. Règle
-- générale dès que plusieurs tables à granularité fine doivent être combinées.
SELECT
    Train.Provider,
    Train.PotentialFraud,
    inp_agg.nb_hospit,
    out_agg.total_outpatient
FROM Train
LEFT JOIN (
    SELECT
        Provider,
        COUNT(DISTINCT ClaimID) AS nb_hospit
    FROM Train_Inpatientdata
    GROUP BY Provider
) AS inp_agg
    ON Train.Provider = inp_agg.Provider
LEFT JOIN (
    SELECT
        Provider,
        SUM(InscClaimAmtReimbursed) AS total_outpatient
    FROM Train_Outpatientdata
    GROUP BY Provider
) AS out_agg
    ON Train.Provider = out_agg.Provider
ORDER BY nb_hospit DESC;


-- ============================================================
-- Requête finale : table complète pour la modélisation (9 variables)
-- Alimente les pipelines R (GLM, LASSO) et Python (XGBoost).
-- Le pipeline R en retient 5 après analyse de multicolinéarité (VIF).
-- COALESCE(..., 0) : un NULL ici est un zéro structurel (un prestataire
-- 100 % ambulatoire n'a simplement aucune ligne dans Train_Inpatientdata),
-- pas une donnée manquante.
-- ============================================================
SELECT
    t.Provider,
    t.PotentialFraud,
    COALESCE(inp.nb_hospit, 0) + COALESCE(outp.nb_outpatient, 0) AS total_claims,
    COALESCE(inp.nb_hospit, 0) AS nb_hospit,
    COALESCE(outp.nb_outpatient, 0) AS nb_outpatient,
    COALESCE(inp.total_reimb_inp, 0) + COALESCE(outp.total_reimb_out, 0) AS total_reimbursed,
    COALESCE(inp.avg_reimb_inp, 0) AS avg_reimbursed_inp,
    COALESCE(outp.avg_reimb_out, 0) AS avg_reimbursed_out,
    COALESCE(inp.max_reimb_inp, 0) AS max_reimbursed_inp,
    COALESCE(outp.max_reimb_out, 0) AS max_reimbursed_out,
    COALESCE(inp.total_ded_inp, 0) + COALESCE(outp.total_ded_out, 0) AS total_deductible
FROM Train t
LEFT JOIN (
    SELECT
        Provider,
        COUNT(DISTINCT ClaimID) AS nb_hospit,
        SUM(InscClaimAmtReimbursed) AS total_reimb_inp,
        AVG(InscClaimAmtReimbursed) AS avg_reimb_inp,
        MAX(InscClaimAmtReimbursed) AS max_reimb_inp,
        SUM(DeductibleAmtPaid) AS total_ded_inp
    FROM Train_Inpatientdata
    GROUP BY Provider
) inp ON t.Provider = inp.Provider
LEFT JOIN (
    SELECT
        Provider,
        COUNT(DISTINCT ClaimID) AS nb_outpatient,
        SUM(InscClaimAmtReimbursed) AS total_reimb_out,
        AVG(InscClaimAmtReimbursed) AS avg_reimb_out,
        MAX(InscClaimAmtReimbursed) AS max_reimb_out,
        SUM(DeductibleAmtPaid) AS total_ded_out
    FROM Train_Outpatientdata
    GROUP BY Provider
) outp ON t.Provider = outp.Provider;


-- ============================================================
-- PARTIE II : VALIDATION AVANT DÉPLOIEMENT
-- Objectif : disposer, pour chaque prestataire, de sa date de dernière
-- activité (hospitalisation OU ambulatoire), afin de contrôler la
-- fraîcheur des données avant de mettre un modèle en production.
-- ============================================================

-- Noms des colonnes de la table (commande propre à SQLite)
PRAGMA table_info(Train_Inpatientdata);

-- Plage de dates des claims hospitaliers 
SELECT
    MIN(ClaimStartDt) AS date_min,
    MAX(ClaimStartDt) AS date_max
FROM Train_Inpatientdata;

-- Piège évité : regarder seulement Train_Inpatientdata ignorerait l'ambulatoire,
-- et un prestataire 100 % ambulatoire n'apparaîtrait même pas dans le résultat.
-- On agrège donc les DEUX tables (une date par prestataire et par table), puis
-- on les joint à Train (LEFT JOIN : tous les prestataires sont conservés).
--
-- Dans SQLite, MAX(a, b) (deux arguments) est le maximum de deux valeurs, mais
-- renvoie NULL si l'une des deux est NULL, d'où le CASE WHEN qui gère les
-- prestataires présents dans une seule table (ailleurs : GREATEST(a, b)).
-- La logique est écrite UNE fois, dans une vue, puis réutilisée par les contrôles.
DROP VIEW IF EXISTS v_derniere_activite;

CREATE VIEW v_derniere_activite AS
SELECT
    t.Provider,
    inp.derniere_activite_inp,
    outp.derniere_activite_out,
    CASE
        WHEN inp.derniere_activite_inp IS NULL THEN outp.derniere_activite_out
        WHEN outp.derniere_activite_out IS NULL THEN inp.derniere_activite_inp
        ELSE MAX(inp.derniere_activite_inp, outp.derniere_activite_out)
    END AS derniere_activite
FROM Train t
LEFT JOIN (
    SELECT Provider, MAX(ClaimStartDt) AS derniere_activite_inp
    FROM Train_Inpatientdata
    GROUP BY Provider
) inp ON t.Provider = inp.Provider
LEFT JOIN (
    SELECT Provider, MAX(ClaimStartDt) AS derniere_activite_out
    FROM Train_Outpatientdata
    GROUP BY Provider
) outp ON t.Provider = outp.Provider;

-- Contrôle 1 : une ligne par prestataire (pas de fan-out), attendu : 5410
SELECT COUNT(*) AS nb_lignes
FROM v_derniere_activite;

-- Contrôle 2 : aucun prestataire sans date de dernière activité, attendu : 0
SELECT COUNT(*) AS nb_providers_sans_date
FROM v_derniere_activite
WHERE derniere_activite IS NULL;

-- Contrôle 3 (à l'oeil) : sur des prestataires présents dans les deux tables,
-- vérifier que derniere_activite est bien la plus récente des deux dates
SELECT Provider, derniere_activite_inp, derniere_activite_out, derniere_activite
FROM v_derniere_activite
WHERE derniere_activite_inp IS NOT NULL
  AND derniere_activite_out IS NOT NULL
LIMIT 10;

-- Export : une ligne par prestataire (Provider, derniere_activite)
SELECT Provider, derniere_activite
FROM v_derniere_activite;
