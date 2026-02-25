import joblib
from tabulate import tabulate
import pandas as pd
pd.set_option('display.float_format', '{:.6f}'.format)

from sklearn import (ensemble, linear_model, neighbors, svm, tree, discriminant_analysis, naive_bayes)
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (LabelEncoder, PolynomialFeatures)

import xgboost as xgb
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

def importar_csv(archivo='df_entrenamiento.csv', tipoimport='1'):
    # Cargar el archivo CSV en un DataFrame
    if tipoimport == '1':
        dataframe = pd.read_csv(archivo, dtype=str)
    else:
        dataframe = pd.read_csv(archivo, dtype=float)
    return dataframe


def convertir_date(dataframe):
    # Convertir la columna 'dt' a formato datetime
    dataframe['DF_fecha_date'] = pd.to_datetime(dataframe['dt'], format='%m/%d/%y')

    # Crear columnas separadas para año, mes y día
    dataframe['DF_año'] = dataframe['DF_fecha_date'].dt.year
    dataframe['DF_mes'] = dataframe['DF_fecha_date'].dt.month
    dataframe['DF_dia'] = dataframe['DF_fecha_date'].dt.day

    return dataframe


def guardar_csv(dataframe, archivo_salida):
    # Guardar el DataFrame en un archivo CSV
    dataframe.to_csv(archivo_salida, index=False)
    print(f"Archivo guardado como {archivo_salida}")



def eliminarcolumna(dataframe, columna):
    # Eliminar la columna 'columna'
    dataframe = dataframe.drop(columna, axis=1)
    return dataframe


def describir(dataframe):
    print('--------------------------------------------------------------------')
    print(dataframe.info())
    print('--------------------------------------------------------------------')
    print(dataframe.describe())
    print('--------------------------------------------------------------------')
    print(dataframe.head())
    print('--------------------------------------------------------------------')


def convertir_columna(dataframe, columna, nueva_columna, tipo=1):
    if tipo == 1:
        dataframe[nueva_columna] = pd.to_numeric(dataframe[columna], errors='coerce')
    elif tipo == 2:
        dataframe[nueva_columna] = pd.to_datetime(dataframe[columna], errors='coerce')
    return dataframe


def columnas_a_numerico(dataframe):
    dataframe = convertir_columna(dataframe, 'Durazno', 'DF_Durazno', 1)
    dataframe = convertir_columna(dataframe, 'Durazno_level', 'DF_Durazno_level', 1)
    dataframe = convertir_columna(dataframe, 'Sarandi_del_yi', 'DF_Sarandi_del_yi', 1)
    dataframe = convertir_columna(dataframe, 'Polanco_del_yi', 'DF_Polanco_del_yi', 1)
    dataframe = convertir_columna(dataframe, 'Sarandi_del_Yi_level', 'DF_Sarandi_del_Yi_level', 1)
    dataframe = convertir_columna(dataframe, 'Polanco_level', 'DF_Polanco_level', 1)
    dataframe = convertir_columna(dataframe, 'Durazno_level', 'DF_Durazno_level', 1)
    dataframe = convertir_columna(dataframe, 'Polanco_level', 'DF_Polanco_level', 1)
    dataframe = convertir_columna(dataframe, 'Sarandi_del_Yi_precipitation', 'DF_Sarandi_de_Yi_precipitation', 1)
    dataframe = convertir_columna(dataframe, 'Polanco_precipitation', 'DF_Polanco_precipitation', 1)
    dataframe = convertir_columna(dataframe, 'Durazno_precipitation', 'DF_Durazno_precipitation', 1)
    dataframe = convertir_columna(dataframe, 'humedad_suelo', 'DF_humedad_suelo', 1)
    dataframe = convertir_columna(dataframe, 'Temperatura', 'DF_Temperatura', 1)
    dataframe = convertir_columna(dataframe, 'ET', 'DF_ET', 1)
    return dataframe


def columnas_a_numerico1(dataframe):
    dataframe = convertir_columna(dataframe, 'Durazno', 'DF_Durazno', 1)
    dataframe = convertir_columna(dataframe, 'Sarandi_del_yi', 'DF_Sarandi_del_yi', 1)
    dataframe = convertir_columna(dataframe, 'Polanco_del_yi', 'DF_Polanco_del_yi', 1)
    dataframe = convertir_columna(dataframe, 'Sarandi_del_Yi_level', 'DF_Sarandi_del_Yi_level', 1)
    dataframe = convertir_columna(dataframe, 'Polanco_level', 'DF_Polanco_level', 1)
    dataframe = convertir_columna(dataframe, 'Polanco_level', 'DF_Polanco_level', 1)
    dataframe = convertir_columna(dataframe, 'Sarandi_del_Yi_precipitation', 'DF_Sarandi_de_Yi_precipitation', 1)
    dataframe = convertir_columna(dataframe, 'Polanco_precipitation', 'DF_Polanco_precipitation', 1)
    dataframe = convertir_columna(dataframe, 'Durazno_precipitation', 'DF_Durazno_precipitation', 1)
    dataframe = convertir_columna(dataframe, 'humedad_suelo', 'DF_humedad_suelo', 1)
    dataframe = convertir_columna(dataframe, 'Temperatura', 'DF_Temperatura', 1)
    dataframe = convertir_columna(dataframe, 'ET', 'DF_ET', 1)
    return dataframe


def crear_y_evaluar_modelos(dataframe, tipo):
    dataframe = dataframe.sample(frac=1).reset_index(drop=True)
    dataframe = eliminarcolumna(dataframe, 'DF_dia')
    dataframe = eliminarcolumna(dataframe, 'DF_Sarandi_de_Yi_precipitation')
    dataframe = eliminarcolumna(dataframe, 'DF_Polanco_precipitation')
    dataframe = eliminarcolumna(dataframe, 'DF_Durazno_precipitation')
    dataframe = eliminarcolumna(dataframe, 'DF_humedad_suelo')
    dataframe = eliminarcolumna(dataframe, 'DF_Temperatura')
    dataframe = eliminarcolumna(dataframe, 'DF_ET')

    # Definir X como todas las columnas que comienzan con "DF_", excepto 'DF_Durazno_level'
    X = dataframe[[col for col in dataframe.columns if col.startswith('DF_') and col != 'DF_Durazno_level']]


    # Definir y como la columna objetivo
    y = dataframe['DF_Durazno_level']
    model = None
    # Dividir los datos en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Selección del modelo basado en el tipo
    if tipo == 1:  # Regresión Lineal
        model = linear_model.LinearRegression()
    elif tipo == 2:  # Regresión Logística
        model = linear_model.LogisticRegression(max_iter=1000)
        le = LabelEncoder()
        y = le.fit_transform(y)

        # Luego usa regresión logística
        model.fit(X, y)
    elif tipo == 3:  # Regresión Polinomial (grado 4)
        poly = PolynomialFeatures(degree=2)
        X_poly = poly.fit_transform(X)
        model = linear_model.LinearRegression()
        model.fit(X_poly, y)
        y_pred = model.predict(X_poly)
        print('====================================================================')
        print('Modelo: Regresión Polinomial (grado 4)')
        print('Mean Absolute Error (MAE):', mean_absolute_error(y, y_pred))
        print('Mean Squared Error (MSE):', mean_squared_error(y, y_pred))
        print('R2 Score:', r2_score(y, y_pred))
        print('====================================================================')
        modelo_lista = ['Modelo: Regresión Polinomial (grado 4)','-', mean_absolute_error(y, y_pred), mean_squared_error(y, y_pred), r2_score(y, y_pred)]
        lista_evaluacion_modelos.append(modelo_lista)
    elif tipo == 4:  # AdaBoost
        model = ensemble.AdaBoostRegressor()
    elif tipo == 5:  # Random Forest
        model = ensemble.RandomForestRegressor()
    elif tipo == 6:  # Gradient Boosting
        model = ensemble.GradientBoostingRegressor()
    elif tipo == 7:  # KNN
        model = neighbors.KNeighborsRegressor()
    elif tipo == 8:  # SVM
        model = svm.SVR()
    elif tipo == 9:  # MLP
        pass
#        model = neural_network.MLPRegressor(max_iter=500)
    elif tipo == 10 or tipo ==100:  # XGBoost
        model = xgb.XGBRegressor(
            n_estimators= 250,
            learning_rate=0.5, ##0.3,
            max_depth=16,
            min_child_weight=1,
            subsample=1,
            colsample_bytree=1,
            gamma=0,
            reg_alpha=0,
            reg_lambda=1,
            objective='reg:squarederror',
            random_state=0
            )
    elif tipo == 11:  # LightGBM
        model = LGBMRegressor()
    elif tipo == 12:  # CatBoost
        model = CatBoostRegressor(verbose=0)
    elif tipo == 13:  # Elastic Net
        model = linear_model.ElasticNet()
    elif tipo == 14:  # Bayesian Ridge
        model = linear_model.BayesianRidge()
    elif tipo == 15:  # Árbol de decisión
        model = tree.DecisionTreeRegressor(
            criterion= 'squared_error',
            splitter= 'best',
            max_depth= 250,
            min_samples_split= 2,
            min_samples_leaf= 1,
            max_features= None,
            random_state= None,
            max_leaf_nodes= 1065,
            min_impurity_decrease= 0.0,
            ccp_alpha= 0.0
            )
    elif tipo == 16:  # Naive Bayes
        model = naive_bayes.GaussianNB()
    elif tipo == 17:  # QDA
        model = discriminant_analysis.QuadraticDiscriminantAnalysis()
    elif tipo == 18:  # LDA
       model = discriminant_analysis.LinearDiscriminantAnalysis()
    elif tipo == 19:  # Ridge
         model = linear_model.Ridge()
    elif tipo == 20:  # Lasso
         model = linear_model.Lasso()

    if model is not None:
        # Entrenamos el modelo
        model.fit(X, y)
        # Realizamos predicciones
        y_pred = model.predict(X)

        # Calculamos el Mean Absolute Error (MAE)
        mae = mean_absolute_error(y, y_pred)

        # Calculamos el Mean Squared Error (MSE)
        mse = mean_squared_error(y, y_pred)

        # Calculamos el R2 Score
        r2 = r2_score(y, y_pred)

        # Imprimimos los resultados
        print('====================================================================')
        print(f'Modelo: {model.__class__.__name__}')
        print('Acuracy:', model.score(X, y))
        print('Mean Absolute Error (MAE):', mae)
        print('Mean Squared Error (MSE):', mse)
        print('R2 Score:', r2)
        print('====================================================================')
        modelo_lista = [model.__class__.__name__, model.score(X, y), mae, mse, r2]
        lista_evaluacion_modelos.append(modelo_lista)
        # Guardar el modelo entrenado
        modelo_nombre = f'modelo_{tipo}.joblib'  # Puedes personalizar el nombre del archivo
        joblib.dump(model, modelo_nombre)
        print(f'Modelo guardado como: {modelo_nombre}')

def agregar_escorrentia(dataframe):
    cs_durazno = 10 # Capacidad de Absorcion del Suelo (el valor es enntre 5 y 10)
    cs_polanco = 6 # Capacidad de Absorcion del Suelo (el valor es enntre 3 y 6)
    cs_sarandi = 12 # Capacidad de Absorcion del Suelo (el valor es enntre 6 y 12)
    dataframe['DF_Durazno_PrecipCorregida'] = dataframe['DF_Durazno_precipitation']      - cs_durazno * (1- dataframe['DF_humedad_suelo'])*(1-0.01*dataframe['DF_Temperatura'] +0.05*dataframe['DF_ET'])
    dataframe['DF_Polanco_PrecipCorregida'] = dataframe['DF_Polanco_precipitation']      - cs_polanco * (1- dataframe['DF_humedad_suelo'])*(1-0.01*dataframe['DF_Temperatura'] +0.05*dataframe['DF_ET'])
    dataframe['DF_Sarandi_PrecipCorregida'] = dataframe['DF_Sarandi_de_Yi_precipitation']- cs_sarandi * (1- dataframe['DF_humedad_suelo'])*(1-0.01*dataframe['DF_Temperatura'] +0.05*dataframe['DF_ET'])
    return dataframe


def crear_predicciones(modelonombre, archivosalida):
    model_cargado = joblib.load(modelonombre)
    df_validar = importar_csv('verify_data_est.csv')
    df_validar = convertir_date(df_validar)  # Convierte 'dt' a 'año', 'mes' y 'dia' y crea la columna fecha
                                             # en formato date
    df_validar = columnas_a_numerico1(df_validar)
    df_validar = eliminarcolumna(df_validar, 'DF_fecha_date')
    df_validar = agregar_escorrentia(df_validar)
    df_validar = eliminarcolumna(df_validar, 'DF_humedad_suelo')
    df_validar = eliminarcolumna(df_validar, 'DF_Temperatura')
    df_validar = eliminarcolumna(df_validar, 'DF_ET')
    df_validar = columnas_a_numerico1(df_validar)
    df_validar = eliminarcolumna(df_validar, 'DF_dia')
    df_validar = eliminarcolumna(df_validar, 'DF_Sarandi_de_Yi_precipitation')
    df_validar = eliminarcolumna(df_validar, 'DF_Polanco_precipitation')
    df_validar = eliminarcolumna(df_validar, 'DF_Durazno_precipitation')
    df_validar = eliminarcolumna(df_validar, 'DF_humedad_suelo')
    df_validar = eliminarcolumna(df_validar, 'DF_Temperatura')
    df_validar = eliminarcolumna(df_validar, 'DF_ET')

    X = df_validar[[col for col in df_validar.columns if col.startswith('DF_') and col != 'DF_Durazno_level']]

    predicciones = model_cargado.predict(X)

    df_validar['Durazno_level'] = predicciones
    df_validar=df_validar[[col for col in df_validar.columns if not col.startswith('DF_')]]
    df_validar.describe()
    pd.set_option('display.float_format', '{:.6f}'.format)
    print('====================================================================================================')
    print(' Guardando archivo con predicciones en: ' + archivosalida)
    df_validar.to_csv(archivosalida, index=False)
    print('====================================================================================================')


#######################################################################################################################
#####################                  Main                  ##########################################################
#######################################################################################################################
original_txt = importar_csv('df_entrenamiento.csv')    # Carga df y lo 'bate' en 'original_txt'
df_con_fechas = convertir_date(original_txt)  # Convierte 'dt' a 'año', 'mes' y 'dia' y crea la columna fecha
                                              # en formato date
df_con_fechas= columnas_a_numerico(df_con_fechas)
df_con_fechas = eliminarcolumna(df_con_fechas,'DF_fecha_date')
df_con_fechas1 = agregar_escorrentia(df_con_fechas)
df_con_fechas1 = eliminarcolumna(df_con_fechas1,'DF_humedad_suelo')
df_con_fechas1 = eliminarcolumna(df_con_fechas1,'DF_Temperatura')
df_con_fechas1 = eliminarcolumna(df_con_fechas1,'DF_ET')
df_float = columnas_a_numerico(df_con_fechas1)
describir(df_float)

lista_evaluacion_modelos = [['Modelo', 'MAE', 'MSE', 'RMSE', 'R2']]
for i in range(1,21):
     if i in (10, 15):
         print('Creando y Entrenando MODELO :', i)
         crear_y_evaluar_modelos(df_float, i)

def formatear_filas(lista):
    return [
        [f"{x:05.8f}" if isinstance(x, float) else x for x in fila]
        for fila in lista
    ]


lista_evaluacion_modelos = formatear_filas(lista_evaluacion_modelos)

print('====================================================================================================')
print(tabulate(lista_evaluacion_modelos, headers='firstrow', tablefmt='pretty', floatfmt="05.8f"))
print('====================================================================================================')

crear_predicciones('modelo_10.joblib','predicciones_XBOOST.csv')
crear_predicciones('modelo_15.joblib','predicciones_RANDOM.csv')
