import numpy as np
import cv2

def mejorar_contraste_local(imagen, limite_corte=2.0, tamano_rejilla=(8, 8)):
    # Convertir la imagen de BGR al espacio de color LAB
    lab = cv2.cvtColor(imagen, cv2.COLOR_BGR2LAB)
    
    # Separar los canales L, A y B
    l, a, b = cv2.split(lab)
    
    # Crear el objeto CLAHE con el límite de corte y tamaño de rejilla definidos
    clahe = cv2.createCLAHE(clipLimit=limite_corte, tileGridSize=tamano_rejilla)
    
    # Aplicar la ecualización al canal de luminancia
    l_mejorado = clahe.apply(l)
    
    # Fusionar los canales procesados de nuevo
    fusionado = cv2.merge((l_mejorado, a, b))
    
    # Convertir de regreso al espacio de color BGR
    return cv2.cvtColor(fusionado, cv2.COLOR_LAB2BGR)

def aumentar_saturacion(imagen, factor=1.5):
    # Convertir a espacio HSV y asegurar tipo flotante para cálculos
    hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV).astype(np.float32)
    
    # Multiplicar el canal de saturación (índice 1) por el factor dado
    hsv[..., 1] *= factor
    
    # Recortar valores para asegurar que permanezcan en el rango válido [0, 255]
    hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
    
    # Convertir de regreso a entero de 8 bits y espacio BGR
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def obtener_mascara_objeto(imagen, inverso=False, umbral=None):
    # Convertir imagen a escala de grises
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    
    # Aplicar desenfoque gaussiano para reducir ruido de alta frecuencia
    desenfocado = cv2.GaussianBlur(gris, (5, 5), 0)

    if umbral is None:
        # Determinar tipo de umbralización basado en si el fondo es claro u oscuro
        tipo_umbral = cv2.THRESH_BINARY_INV if inverso else cv2.THRESH_BINARY
        
        # Aplicar umbralización automática de Otsu
        _, mascara = cv2.threshold(desenfocado, 0, 255, tipo_umbral + cv2.THRESH_OTSU)
    else:
        # Determinar tipo de umbralización
        tipo_umbral = cv2.THRESH_BINARY_INV if inverso else cv2.THRESH_BINARY
        
        # Aplicar umbralización manual con el valor proporcionado
        _, mascara = cv2.threshold(desenfocado, umbral, 255, tipo_umbral)

    return mascara

def generar_mapa_profundidad_volumetrico(mascara, fuerza_volumen=0.6, desplazamiento_base=0.4):
    # Calcular la transformada de distancia euclidiana (L2) sobre la máscara binaria
    dist_transform = cv2.distanceTransform(mascara, cv2.DIST_L2, 5)
    
    # Normalizar la distancia al rango [0, 1]
    cv2.normalize(dist_transform, dist_transform, 0, 1.0, cv2.NORM_MINMAX)
    
    # Normalizar la máscara binaria a flotante [0, 1]
    mascara_norm = mascara.astype(np.float32) / 255.0
    
    # Combinar un desplazamiento plano base con el volumen calculado (abultamiento)
    mapa_profundidad = (mascara_norm * desplazamiento_base) + (dist_transform * fuerza_volumen)
    
    # Asegurar que los valores no excedan 1.0
    mapa_profundidad = np.clip(mapa_profundidad, 0, 1.0)
    
    # Aplicar desenfoque suave para evitar bordes dentados (aliasing) en el desplazamiento
    mapa_profundidad = cv2.GaussianBlur(mapa_profundidad, (0, 0), sigmaX=1, sigmaY=1)
    
    return mapa_profundidad

def traslacion_manual_variable(imagen, mapa_profundidad, max_tx):
    # Obtener dimensiones de la imagen
    alto, ancho = imagen.shape[:2]
    
    # Generar rejillas de coordenadas X e Y
    rejilla_y, rejilla_x = np.indices((alto, ancho)).astype(np.float32)

    # Calcular la matriz de desplazamiento horizontal basada en la profundidad
    matriz_desplazamiento = (max_tx * mapa_profundidad).astype(np.float32)
    
    # Calcular coordenada fuente X restando el desplazamiento (Mapeo Inverso)
    src_x = rejilla_x - matriz_desplazamiento
    
    # La coordenada Y permanece igual (sin desplazamiento vertical)
    src_y = rejilla_y

    # Reasignar píxeles usando interpolación bilineal
    deformada = cv2.remap(
        imagen,
        src_x,
        src_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )
    return deformada

def crear_anaglifo_dubois(img_izq, img_der):
    # Convertir a espacio lineal y aplicar decodificación Gamma aproximada (2.2)
    izq_lin = (img_izq.astype(np.float32) / 255.0) ** 2.2
    der_lin = (img_der.astype(np.float32) / 255.0) ** 2.2
    
    # Definir matriz de coeficientes Dubois para el ojo izquierdo
    m_izq = np.array([
        [0.456,  0.500,  0.176],
        [-0.040, -0.038, -0.016],
        [-0.015, -0.021, -0.005]
    ], dtype=np.float32)

    # Definir matriz de coeficientes Dubois para el ojo derecho
    m_der = np.array([
        [-0.043, -0.088, -0.002],
        [0.378,  0.734, -0.018],
        [-0.072, -0.113,  1.226]
    ], dtype=np.float32)
    
    # Reordenar canales de BGR a RGB para la multiplicación matricial
    izq_rgb = izq_lin[..., ::-1]
    der_rgb = der_lin[..., ::-1]

    # Aplicar multiplicación matricial vectorizada (Sumatoria de Einstein)
    salida_izq = np.einsum('ijk,lk->ijl', izq_rgb, m_izq)
    salida_der = np.einsum('ijk,lk->ijl', der_rgb, m_der)
    
    # Sumar proyecciones, recortar al rango [0, 1] y aplicar corrección Gamma
    anaglifo_rgb = np.clip(salida_izq + salida_der, 0.0, 1.0) ** (1.0 / 2.2)
    
    # Convertir de RGB a BGR y escalar a formato de 8 bits
    return (anaglifo_rgb * 255).astype(np.uint8)[..., ::-1]

def procesar_imagen(
    ruta_img,
    separacion_total=50.0,
    mascara_inversa=True,
    params_profundidad=(0.5, 0.5),
    factor_saturacion=1.3,
    limite_clahe=2.0
):

    # Cargar la imagen desde la ruta especificada
    img_original = cv2.imread(ruta_img)
    
    if img_original is None:
        raise FileNotFoundError(f"Error: No se encontró el archivo en {ruta_img}")

    # Mejorar contraste local para facilitar la fusión binocular
    img_procesada = mejorar_contraste_local(
        img_original,
        limite_corte=limite_clahe
    )
    
    # Aumentar saturación para compensar la pérdida espectral
    img_procesada = aumentar_saturacion(img_procesada, factor=factor_saturacion)

    # Generar máscara del objeto (segmentación)
    mascara = obtener_mascara_objeto(img_procesada, inverso=mascara_inversa, umbral=None)

    # Desempaquetar parámetros de profundidad (fuerza de volumen y desplazamiento base)
    fuerza_vol, desp_base = params_profundidad
    
    # Generar mapa de profundidad volumétrico
    mapa_profundidad = generar_mapa_profundidad_volumetrico(
        mascara,
        fuerza_volumen=fuerza_vol,
        desplazamiento_base=desp_base
    )

    # Restaurar el fondo (Inpainting) para tener una base limpia detrás del objeto desplazado
    fondo_limpio = cv2.inpaint(img_procesada, mascara, 3, cv2.INPAINT_TELEA)

    # Calcular desplazamientos simétricos (Paralaje Cruzado)
    desplazamiento_izq = separacion_total / 2.0   # Desplazamiento positivo (Derecha)
    desplazamiento_der = -separacion_total / 2.0  # Desplazamiento negativo (Izquierda)

    # Aplicar deformación geométrica al objeto y a su máscara para la vista izquierda
    obj_deformado_izq = traslacion_manual_variable(img_procesada, mapa_profundidad, max_tx=desplazamiento_izq)
    masc_deformada_izq = traslacion_manual_variable(mascara, mapa_profundidad, max_tx=desplazamiento_izq)

    # Aplicar deformación geométrica al objeto y a su máscara para la vista derecha
    obj_deformado_der = traslacion_manual_variable(img_procesada, mapa_profundidad, max_tx=desplazamiento_der)
    masc_deformada_der = traslacion_manual_variable(mascara, mapa_profundidad, max_tx=desplazamiento_der)

    # Asegurar que las máscaras deformadas sean de un solo canal (escala de grises)
    if masc_deformada_izq.ndim == 3:
        masc_deformada_izq = cv2.cvtColor(masc_deformada_izq, cv2.COLOR_BGR2GRAY)
    if masc_deformada_der.ndim == 3:
        masc_deformada_der = cv2.cvtColor(masc_deformada_der, cv2.COLOR_BGR2GRAY)

    # Convertir máscaras a entero sin signo de 8 bits
    masc_deformada_izq = masc_deformada_izq.astype(np.uint8)
    masc_deformada_der = masc_deformada_der.astype(np.uint8)

    # Componer vista izquierda: Fondo limpio + Objeto desplazado
    vista_izq = fondo_limpio.copy()
    vista_izq[masc_deformada_izq > 10] = obj_deformado_izq[masc_deformada_izq > 10]

    # Componer vista derecha: Fondo limpio + Objeto desplazado
    vista_der = fondo_limpio.copy()
    vista_der[masc_deformada_der > 10] = obj_deformado_der[masc_deformada_der > 10]

    # Fusionar vistas en anaglifo final
    img_anaglifo = crear_anaglifo_dubois(vista_izq, vista_der)

    return img_anaglifo, mapa_profundidad

if __name__ == "__main__":
    # Ruta del archivo de entrada
    ruta_img = "/Users/joshua/Documents/ProgramasEsau/practica7/nino.png"

    try:
        # Ejecutar el procesamiento
        anaglifo_final, mapa_prof = procesar_imagen(
            ruta_img,
            separacion_total=50.0,
            mascara_inversa=True,           # True para fondo blanco, False para fondo oscuro
            params_profundidad=(0.5, 0.5),  # (fuerza_volumen, desplazamiento_base)
            factor_saturacion=1.3,
            limite_clahe=2.0
        )

        # Visualizar resultados
        cv2.imshow("Anaglifo Final (Simetrico)", anaglifo_final)
        cv2.imshow("Mapa de Profundidad", (mapa_prof * 255).astype(np.uint8))
        
        # Esperar tecla para salir
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        # Guardar imagen resultante
        cv2.imwrite("anaglifo_alto_contraste.png", anaglifo_final)
        
    except FileNotFoundError as e:
        print(e)