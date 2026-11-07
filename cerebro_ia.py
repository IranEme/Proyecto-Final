import json
import re
import math

class ClasificadorNaiveBayes:
    def __init__(self, ruta_json):
        with open(ruta_json, 'r', encoding='utf-8') as f:
            self.datos = json.load(f)['intenciones']
        
        self.vocabulario = {}
        self.vocabulario_global = set() 
        self.conteo_intenciones = {}
        self.total_muestras = 0
        self.entrenar()

    def limpiar_texto(self, texto):
        return re.findall(r'\w+', texto.lower())

    def entrenar(self):
        total_oraciones = 0
        for intencion in self.datos:
            tag = intencion['tag']
            self.conteo_intenciones[tag] = 0
            self.vocabulario[tag] = {}
            
            for patron in intencion['patrones']:
                total_oraciones += 1
                self.conteo_intenciones[tag] += 1
                palabras = self.limpiar_texto(patron)
                for palabra in palabras:
                    self.vocabulario[tag][palabra] = self.vocabulario[tag].get(palabra, 0) + 1
                    self.vocabulario_global.add(palabra) 
                    
        self.total_muestras = total_oraciones

    def predecir(self, frase_nueva):
        palabras_usuario = self.limpiar_texto(frase_nueva)
        probabilidades_finales = {}
        
        tamanio_vocab_global = len(self.vocabulario_global) 
        
        for tag, cantidad_oraciones in self.conteo_intenciones.items():
            probabilidad_acumulada = math.log(cantidad_oraciones / self.total_muestras)
            vocabulario_tag = self.vocabulario[tag]
            total_palabras_tag = sum(vocabulario_tag.values())
            
            for palabra in palabras_usuario:
                apariciones = vocabulario_tag.get(palabra, 0)
                probabilidad_palabra = (apariciones + 1) / (total_palabras_tag + tamanio_vocab_global)
                probabilidad_acumulada += math.log(probabilidad_palabra)
                
            probabilidades_finales[tag] = probabilidad_acumulada
            
        intencion_ganadora = max(probabilidades_finales, key=probabilidades_finales.get)
        return intencion_ganadora