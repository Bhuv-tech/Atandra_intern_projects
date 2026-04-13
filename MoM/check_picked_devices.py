import sounddevice as sd

def debug_pick():
    devices = sd.query_devices()
    input_devs = []
    loopback_devs = []
    
    print("\n🔍 Scanning audio devices...")
    for i, dev in enumerate(devices):
        try:
            host_api = sd.query_hostapis(dev['hostapi'])['name'].lower()
        except:
            host_api = "unknown"
            
        name = dev['name']
        name_lower = name.lower()

        if dev['max_input_channels'] > 0:
            input_devs.append((i, name, dev['max_input_channels'], host_api))
        
        if 'wasapi' in host_api:
             if any(kw in name_lower for kw in ['loopback', 'stereo mix', 'cable', 'virtual']):
                loopback_devs.append((i, name, dev['max_input_channels'], host_api))
    
    print("\n--- Potential Loopback Devices ---")
    for d in loopback_devs:
        print(f"ID: {d[0]}, Name: {d[1]}, Channels: {d[2]}, HostAPI: {d[3]}")

    mic_id = sd.default.device[0]
    print(f"\nDefault Mic ID: {mic_id}, Channels: {devices[mic_id]['max_input_channels']}")

debug_pick()
