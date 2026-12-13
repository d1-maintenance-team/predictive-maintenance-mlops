"""Physical metadata for the 14 informative NASA C-MAPSS FD001 sensors (F3)."""

from __future__ import annotations

SENSOR_METADATA: dict[str, dict[str, str]] = {
    "s2": {"name": "LPC outlet temperature (T24)", "unit": "°R", "description": "Température en sortie du compresseur basse pression."},
    "s3": {"name": "HPC outlet temperature (T30)", "unit": "°R", "description": "Température en sortie du compresseur haute pression (indicateur clé d'usure HPC)."},
    "s4": {"name": "LPT outlet temperature (T50)", "unit": "°R", "description": "Température en sortie de turbine basse pression (hausse avec la dégradation)."},
    "s7": {"name": "HPC outlet total pressure (P30)", "unit": "psia", "description": "Pression totale en sortie du compresseur haute pression."},
    "s8": {"name": "Physical fan speed (Nf)", "unit": "rpm", "description": "Vitesse physique de rotation de la soufflante."},
    "s9": {"name": "Physical core speed (Nc)", "unit": "rpm", "description": "Vitesse physique de rotation de l'arbre haute pression."},
    "s11": {"name": "HPC outlet static pressure (Ps30)", "unit": "psia", "description": "Pression statique en sortie du HPC (très sensible à la perte d'efficacité)."},
    "s12": {"name": "Fuel flow to Ps30 ratio (phi)", "unit": "pps/psi", "description": "Rapport débit carburant / pression statique HPC."},
    "s13": {"name": "Corrected fan speed (NRf)", "unit": "rpm", "description": "Vitesse soufflante corrigée des conditions ambiantes."},
    "s14": {"name": "Corrected core speed (NRc)", "unit": "rpm", "description": "Vitesse cœur haute pression corrigée."},
    "s15": {"name": "Bypass ratio (BPR)", "unit": "ratio", "description": "Taux de dilution du flux secondaire sur le flux primaire."},
    "s17": {"name": "Bleed enthalpy (htBleed)", "unit": "—", "description": "Enthalpie de prélèvement d'air sur le compresseur."},
    "s20": {"name": "HPT coolant bleed (W31)", "unit": "lbm/s", "description": "Débit d'air de refroidissement de la turbine haute pression."},
    "s21": {"name": "LPT coolant bleed (W32)", "unit": "lbm/s", "description": "Débit d'air de refroidissement de la turbine basse pression."},
}


def describe_sensor(sensor_id: str) -> dict[str, str]:
    return SENSOR_METADATA.get(sensor_id, {"name": sensor_id, "unit": "", "description": sensor_id})
