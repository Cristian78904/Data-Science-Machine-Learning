# DATA SCIENCE REAL - PREDICCIÓN CON MACHINE LEARNING
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

print("🤖 DATA SCIENCE: PREDICIENDO CON MACHINE LEARNING")

# Cargar datos
df = pd.read_csv('steam.csv')
print(f"📊 {len(df)} juegos para aprender")

# 1. PREPARAR DATOS para que el modelo aprenda
juegos_con_precio = df[df['price'] > 0].copy()
X = juegos_con_precio[['positive_ratings']]  # Lo que VE
y = juegos_con_precio['price']               # Lo que APRENDE

# 2. CREAR CEREBRO ARTIFICIAL que aprende
cerebro_ia = LinearRegression()
cerebro_ia.fit(X, y)  # ¡APRENDE de los datos!

# 3. HACER PREDICCIONES NUEVAS
print("\n🔮 PREDICCIONES DEL MODELO:")
ejemplos = [100, 1000, 5000, 10000, 50000]

for ratings in ejemplos:
    precio_predicho = cerebro_ia.predict([[ratings]])[0]
    print(f"• {ratings:>6} ratings → Precio: ${precio_predicho:.2f}")

# 4. MOSTRAR QUÉ APRENDIÓ
plt.figure(figsize=(10, 5))

# Puntos azules: datos reales
plt.scatter(juegos_con_precio['positive_ratings'], 
           juegos_con_precio['price'], 
           alpha=0.3, color='blue', label='Juegos reales')

# Línea roja: lo que APRENDIÓ el modelo
ratings_range = range(0, 50000, 1000)
precios_predichos = [cerebro_ia.predict([[r]])[0] for r in ratings_range]
plt.plot(ratings_range, precios_predichos, 'red', linewidth=2, 
         label='Lo que APRENDIÓ el modelo')

plt.title('MACHINE LEARNING: EL MODELO APRENDE PATRONES')
plt.xlabel('Ratings del Juego')
plt.ylabel('Precio ($)')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('data_science_real.png', dpi=120)
plt.show()

print("\n✅ DATA SCIENCE COMPLETADO")
print("🤖 El modelo APRENDIÓ a predecir precios")
