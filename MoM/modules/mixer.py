import sounddevice as sd
try:
    from sounddevice import WasapiSettings
except ImportError:
    WasapiSettings = None # Fallback for older sounddevice

import numpy as np
import soundfile as sf
from pathlib import Path
import threading
import time
import librosa # Added for resampling

def get_devices():
    """Returns a list of input and loopback devices."""
    devices = sd.query_devices()
    input_devices = []
    loopback_devices = []
    
    print("\n🔍 Scanning audio devices...")
    for i, dev in enumerate(devices):
        try: host_api_info = sd.query_hostapis(dev['hostapi'])
        except: continue
        
        host_api_name = host_api_info['name'].lower()
        name = dev['name']
        name_lower = name.lower()

        # Regular input devices (Mics)
        if dev['max_input_channels'] > 0:
            input_devices.append((i, name))
        
        # System Sound Candidates (Loopback, Stereo Mix, etc)
        # 1. Inputs that act as loopback (e.g. Stereo Mix)
        if any(kw in name_lower for kw in ['stereo mix', 'stereo input', 'wave out', 'what u hear']):
            if dev['max_input_channels'] > 0:
                print(f"✅ Found Input-based Loopback: {name} (Device {i})")
                loopback_devices.append((i, name))

        # 2. WASAPI Output Loopback (Speakers, Cables, Headphones)
        elif 'wasapi' in host_api_name:
             keywords = ['loopback', 'cable', 'virtual', 'speakers', 'headphones']
             if any(kw in name_lower for kw in keywords):
                if dev['max_output_channels'] > 0:
                    print(f"✅ Found WASAPI Output Loopback: {name} (Device {i})")
                    loopback_devices.append((i, name))
            
    return input_devices, loopback_devices

class BackgroundRecorder:
    def __init__(self):
        self.is_recording = False
        self.frames_mic = []
        self.frames_sys = []
        self.stream_mic = None
        self.stream_sys = None
        self.target_sr = 16000
        self.actual_sr_mic = 16000
        self.actual_sr_sys = 16000
        self.channels_mic = 1
        self.channels_sys = 1
        self.output_path = None

    def _callback_mic(self, indata, frames, time, status):
        if status: print(f"🎤 Mic Status: {status}")
        self.frames_mic.append(indata.copy())

    def _callback_sys(self, indata, frames, time, status):
        if status: print(f"🔊 Sys Status: {status}")
        self.frames_sys.append(indata.copy())

    def start(self, mode, output_path="data/audio/recording.wav"):
        self.is_recording = True
        self.frames_mic = []
        self.frames_sys = []
        self.output_path = output_path
        
        input_devs, loopback_devs = get_devices()
        mic_id = sd.default.device[0]

        if mode in ['offline', 'mixed']:
            mic_info = sd.query_devices(mic_id)
            mic_max_ch = int(mic_info['max_input_channels'])
            mic_def_sr = int(mic_info['default_samplerate'])
            
            # Prioritize native SR first to avoid driver-level artifacts (snapping)
            for sr in [mic_def_sr, self.target_sr, 44100, 48000]:
                for ch in [mic_max_ch, 2, 1]:
                    if ch <= 0: continue
                    try:
                        self.stream_mic = sd.InputStream(
                            samplerate=sr, channels=ch, device=mic_id, 
                            blocksize=2048, # Larger blocksize
                            latency='low',  # Mic needs low latency to sync
                            callback=self._callback_mic
                        )
                        self.stream_mic.start()
                        self.actual_sr_mic = sr
                        self.channels_mic = ch
                        print(f"✅ Started Mic (ID {mic_id}, SR {sr}, Ch {ch})")
                        success = True
                        break
                    except: continue
                if success: break
            if not success:
                print(f"❌ Could not start Mic stream.")
                self.stream_mic = None

        if mode in ['system', 'mixed']:
            if not loopback_devs:
                self.stop()
                raise RuntimeError("No WASAPI loopback device found.")
            
            success = False
            for loop_id, loop_name in loopback_devs:
                sys_info = sd.query_devices(loop_id)
                sys_max_ch = int(sys_info['max_input_channels'])
                sys_def_sr = int(sys_info['default_samplerate'])
                
                # Prioritize native SR first
                for sr in [sys_def_sr, self.target_sr, 44100, 48000]:
                    # For WASAPI Loopback, we often need the same channels as the output
                    # (Usually 2, but could be what the device reports as max_output_channels)
                    out_ch = int(sys_info['max_output_channels'])
                    for ch in [2, out_ch, 1]:
                        if ch <= 0: continue
                        try:
                            # WASAPI Loopback requires special settings
                            extra = None
                            if WasapiSettings:
                                try:
                                    extra = WasapiSettings()
                                    extra.loopback = True # Set attribute instead of constructor
                                except:
                                    extra = None # In case attribute name differs
                            
                            self.stream_sys = sd.InputStream(
                                samplerate=sr, channels=ch, device=loop_id, 
                                blocksize=2048, # Larger blocksize
                                latency='high', # High latency for stability
                                extra_settings=extra, # ENABLE LOOPBACK
                                callback=self._callback_sys
                            )
                            self.stream_sys.start()
                            self.actual_sr_sys = sr
                            self.channels_sys = ch
                            print(f"✅ Started System Loopback (ID {loop_id}, SR {sr}, Ch {ch})")
                            success = True
                            break
                        except Exception as e: 
                            # If WASAPI fails, log it for debugging
                            print(f"⚠️ WASAPI Loopback {loop_id} failed with SR={sr}, Ch={ch}: {e}")
                            
                            # If WASAPI fails, it might be a regular input (like 'Stereo Mix') 
                            # which doesn't need 'loopback=True'
                            try:
                                self.stream_sys = sd.InputStream(
                                    samplerate=sr, channels=ch, device=loop_id, 
                                    blocksize=2048,
                                    latency='high',
                                    callback=self._callback_sys
                                )
                                self.stream_sys.start()
                                self.actual_sr_sys = sr
                                self.channels_sys = ch
                                print(f"✅ Started System Regular Input (ID {loop_id}, SR {sr}, Ch {ch})")
                                success = True
                                break
                            except: continue
                    if success: break
                if success: break
            
            if not success:
                print(f"❌ Could not start System stream.")
                self.stream_sys = None

    def stop(self):
        self.is_recording = False
        if self.stream_mic:
            self.stream_mic.stop(); self.stream_mic.close(); self.stream_mic = None
        if self.stream_sys:
            self.stream_sys.stop(); self.stream_sys.close(); self.stream_sys = None
        
        print("Stopped recording. Processing...")
        
        def process_audio(frames, actual_sr):
            if not frames: return None
            data = np.concatenate(frames)
            # Merge channels
            if data.shape[1] > 1:
                data = np.mean(data, axis=1)
            else:
                data = data.flatten()
            
            # Resample to target_sr
            if actual_sr != self.target_sr:
                data = librosa.resample(data, orig_sr=actual_sr, target_sr=self.target_sr)
            return data

        mic_data = process_audio(self.frames_mic, self.actual_sr_mic)
        sys_data = process_audio(self.frames_sys, self.actual_sr_sys)
        
        final_audio = None
        if mic_data is not None and sys_data is not None:
            min_len = min(len(mic_data), len(sys_data))
            final_audio = (mic_data[:min_len] + sys_data[:min_len]) / 2
        elif mic_data is not None:
            final_audio = mic_data
        elif sys_data is not None:
            final_audio = sys_data
        
        if final_audio is not None and self.output_path:
            peak = np.max(np.abs(final_audio))
            if peak > 0: final_audio = final_audio / peak
            
            Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
            sf.write(self.output_path, final_audio, self.target_sr, subtype='PCM_16')
            print(f"✅ Saved to {self.output_path}")
            return self.output_path
        return None

recorder = BackgroundRecorder()

def record_meeting(mode, duration=10, output_path="data/audio/meeting.wav"):
    recorder.start(mode, output_path)
    time.sleep(duration)
    return recorder.stop()

if __name__ == "__main__":
    record_meeting('mic', duration=5, output_path="data/audio/test_mic.wav")
