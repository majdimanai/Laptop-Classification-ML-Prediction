import pandas as pd


def classify_pc(row):
    gpu, ram, cpu = row['Gpu'],row['Ram'],row['Cpu']
    # Liste des GPU gaming haut de gamme
    gaming_gpus = [
        'Nvidia GeForce GTX 1060', 'Nvidia GeForce GTX 1070', 'Nvidia GeForce GTX 1080',
        'AMD Radeon RX 560', 'AMD Radeon RX 580', 'Nvidia GeForce GTX 980M', 'Nvidia GeForce GTX 970M',
        'Nvidia GeForce GTX 960M', 'Nvidia GeForce GTX 1050Ti', 'Nvidia GeForce GTX 1050', 'AMD Radeon RX 540',
        'Nvidia Quadro M2200M', 'Nvidia Quadro M2000M', 'Nvidia GeForce GTX 1050M'
    ]

    # Critères pour un PC gaming (RAM, CPU et GPU)
    gaming_ram = 8  # Minimum 8 GB de RAM
    gaming_cpus = ['Intel Core i7', 'Intel Core i5', 'AMD Ryzen']  # Processeurs puissants pour gaming

    # Liste des GPU pour un PC d'apprentissage (moins performants)
    learning_gpus = ['Intel HD Graphics', 'AMD Radeon R4 Graphics', 'Intel Iris Graphics', 'Nvidia GeForce 920MX']

    # Critères pour un PC d'apprentissage
    learning_ram = 4  # Moins de RAM pour l'apprentissage
    learning_cpus = ['Intel Core i3', 'AMD A6', 'Intel Celeron', 'AMD E-Series']  # Processeurs plus basiques

    # Extraction de la RAM en nombre (par exemple '8GB' devient 8)
    ram_value = int(ram.replace('GB', ''))

    # Vérification des critères pour un PC Gaming
    if any(gpu_model in gpu for gpu_model in gaming_gpus) and ram_value >= gaming_ram and any(
            cpu_model in cpu for cpu_model in gaming_cpus):
        return "Gaming PC"

    # Vérification des critères pour un PC d'Apprentissage
    elif ram_value <= learning_ram and any(gpu_model in gpu for gpu_model in learning_gpus) and any(
            cpu_model in cpu for cpu_model in learning_cpus):
        return "Learning PC"

    # Si les critères ne correspondent pas à un PC de gaming ou d'apprentissage
    return "Other PC"


# Charger le fichier Excel

# Charger le fichier CSV
df = pd.read_csv('laptop_data.csv')

# 1. Transformation de la colonne 'Cpu' en ajoutant un numéro unique pour chaque valeur
df['Cpu_num'] = df['Cpu'].factorize()[0] + 1  # La méthode factorize génère des indices numériques pour chaque valeur unique dans 'Cpu'

# 2. Transformation de la colonne 'Ram' en ajoutant un numéro unique pour chaque valeur
ram_mapping = {'2GB': 1, '4GB': 2, '6GB': 3, '8GB': 4, '12GB': 5, '16GB': 6, '24GB': 7, '32GB': 8, '64GB': 9}
df['Ram_num'] = df['Ram'].map(ram_mapping)  # Attribue les valeurs numériques pour chaque capacité RAM

# 3. Transformation de la colonne 'Gpu' en ajoutant un numéro unique pour chaque valeur
df['Gpu_num'] = df['Gpu'].factorize()[0] + 1  # La méthode factorize génère des indices numériques pour chaque valeur unique dans 'Gpu'

# Appliquer la fonction generate_labels à chaque ligne
df['Label'] = df.apply(classify_pc, axis=1)

# Afficher les résultats
df.to_csv('laptop_data_result_final.csv', index=False)
# Afficher un aperçu du DataFrame modifié (optionnel)
print(df.head())