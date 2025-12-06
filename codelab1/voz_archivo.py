import sounddevice as sd
from scipy.io.wavfile import write
import speech_recognition as sr
import tempfile, os

SRATE = 16000     # tasa de muestreo
DUR = 5           # segundos

print("Grabando... habla ahora!")
audio = sd.rec(int(DUR*SRATE), samplerate=SRATE, channels=1, dtype='int16')
sd.wait()
print("Listo, procesando...")

# guarda a WAV temporal
tmp_wav = tempfile.mktemp(suffix=".wav")
write(tmp_wav, SRATE, audio)

# reconoce con SpeechRecognition
r = sr.Recognizer()
with sr.AudioFile(tmp_wav) as source:
    data = r.record(source)

try:
    texto = r.recognize_google(data, language="es-ES")
    if("hola") in texto.lower():
        print("!Hola, bienvenido al curso!")
    elif "abrir google" in texto.lower():
        import webbrowser
        webbrowser.open("https://www.google.com")
    elif "hora" in texto.lower():
        from datetime import datetime
        print("Hora actual:", datetime.now().strftime("%H:%M"))

    elif "precio de" in texto and "steam" in texto:
        juego = texto.replace("precio de", "").replace("en steam", "").strip().replace(" ", "+")
        import webbrowser
        webbrowser.open(f"https://store.steampowered.com/search/?term={juego}")
        print(f"Buscando precio de {juego} en Steam...")

    elif "cuéntame un chiste" in texto or "dime un chiste" in texto:
        print("Por qué la gallina cruzó el camino? Para llegar al otro lado.")
        
    else:
        print("Comando no reconocido.")
except sr.UnknownValueError:
    print("No se entendió el audio.")
except sr.RequestError as e:
    print("Error:", e)
finally:
    if os.path.exists(tmp_wav):
        os.remove(tmp_wav)