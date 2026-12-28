# PHerc1447 · decisión antes de alquilar

**En pausa.** No se creó una instancia, no se abrió SSH y no se transfirieron datos. No hay autorización para gasto. Las cifras siguientes son escenarios para evaluar una sola vuelta. «Hoja» se interpreta provisionalmente como una vuelta completa para inspección. No se ha demostrado que una vuelta sea una unidad física de papiro. El rollo completo requiere una segunda decisión.

## Qué falta para encargar el trabajo

1. Recorrer pliegues independientes de los usados para seleccionar la costura. Verificar el cierre en el corte angular y el eje longitudinal. El desplazamiento de propiedad calibrado en D y el margen 14 no son reglas globales. Las correspondencias físicas aún necesitan referencias distintas del propio campo.
2. Acreditar simultáneamente distorsión, continuidad y cobertura. Turn-slim conserva deformaciones marcadas incluso cuando sus cartas no se solapan. El despliegue auxiliar de baja distorsión produce miles de cartas. En ambos casos hay que conservar la conectividad y muestrear la costura sobre la superficie. Una imagen PNG aislada puede presentar saltos. La única hipótesis de fibra no justifica activar el peso ni habilitar una inferencia masiva.
3. Reproducir el entorno Linux y las pruebas del motor en el host propuesto. El programa local usa un binario de macOS y las bibliotecas E26 de esa plataforma. No copiarlos a Linux. El paquete SSH [E26](../E26/PLAN.md) tiene su propia receta y controles. No ejecuta automáticamente E27. No cambiar sus condiciones para permitir una corrida.

## Piloto remoto propuesto, solo tras aprobación

Primera opción de inspección, −91 con turn-slim sin E24 y sin curvas. Es el nivel sin cruce propio residual en A del ensamblado y sin anclas E23 asignadas solo a la vuelta contraria en D. Usar −90 en una banda de control para comprobar identidad entre vueltas. Esta selección no concede aprobación científica.

- Recomiendo una máquina con al menos 16 vCPU, idealmente 24–32 con buen ancho de banda de memoria, 96–128 GB de RAM, 1 TB NVMe como espacio de trabajo rotativo y una RTX 4090 de 24 GB si se prueba cálculo acelerado. La ejecución aquí medida es CPU. No se ha demostrado aceleración del solver por GPU. Priorizar CPU, memoria y disco. Antes de aceptar una oferta confirmar recursos dedicados, compatibilidad, tráfico y espacio real para salida y respaldo.
- Empezar con dos trabajadores y fijar los hilos de BLAS. Probar cuatro trabajadores si la memoria disponible y las lecturas lo permiten. Registrar RSS, CPU, latencias de E/S, disco, GPU cuando corresponda, velocidad por estrato, fallos y coste cada 15 s. Reservar de 1 a 3 h para calibrar unos bloques ordinarios y pliegues tanto conocidos como reservados. Es un límite de presupuesto inicial, no una promesa de completar el piloto. Cortar y revisar si no alcanza.
- Separar insumos, resultados inmutables y directorios parciales por receta, geometría, bloque, margen y nivel. Ejecutar por SSH en una sesión persistente con registro y código de salida. Volver a comprobar cada huella al restaurar. Enviar copias a almacenamiento privado verificado antes de liberar el disco local. Mantener los recibos de los fallos. El almacenamiento de una máquina destruida no es respaldo. No hay tope automático de gasto configurado. Requiere una revisión de precio y parada efectiva antes de iniciar.
- Revisar primero las salidas de los controles locales en Linux. Después, usar la muestra estratificada para elegir concurrencia, tiempo y capacidad. La primera hoja solo se calcularía después de esa segunda estimación. Una sola vuelta no valida el rollo entero.

## Coste de referencia

La página de [tarifas de Vast](https://vast.ai/pricing) publicó como mediana de referencia 0,44 USD/h para RTX 4090 al hacer esta consulta. Se usó esa cifra como unidad de cálculo. Los precios cambian con el mercado y la combinación de CPU, memoria y disco puede resultar más cara. La [documentación de precios](https://docs.vast.ai/guides/instances/pricing) distingue el coste de cómputo de almacenamiento y transferencias. Hace falta sumar también preparación, validación, repeticiones y respaldo. El límite inicial de 1 a 3 h equivaldría a 0,44–1,32 USD de cómputo a esa tarifa.

El índice de candidatos de E26 (`../E26/ensayos/real100/candidates.json`) contiene 8.320 coordenadas candidatas a −91 y 8.494 a −90, antes de descartar dominios vacíos. Para una geometría de −91 y cuatro trabajadores, el tiempo ideal es 8.320 × segundos medios por bloque ÷ 4 ÷ 3.600. La media efectiva debe medirse con los cuatro trabajos simultáneos. Se excluye la cola final de bloques lentos.

| Media hipotética por bloque | Tiempo por −91 | Cómputo a 0,44 USD/h |
|---:|---:|---:|
| 30 s | 17,3 h | 7,63 USD |
| 120 s | 69,3 h | 30,51 USD |
| 600 s | 346,7 h | 152,53 USD |

Son escenarios de sensibilidad. El piloto local sobrerrepresenta pliegues muy lentos. No es válido tomar directamente su media como precio del rollo. El terabyte propuesto solo es espacio de trabajo. A 100 MB por candidato, conservar 8.320 salidas exigiría 832 GB decimales antes de conteos de halo, CT, atlas adicionales y respaldo. Planificar transferencia por lotes y recalcular esa hipótesis con el conjunto de calibración.
