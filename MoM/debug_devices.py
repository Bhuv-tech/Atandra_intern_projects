import sounddevice as sd

print("\n🔍 Audio Devices and Host APIs Check:\n")
devices = sd.query_devices()
current_host_api = -1

for i, dev in enumerate(devices):
    if dev['hostapi'] != current_host_api:
        current_host_api = dev['hostapi']
        host_api_name = sd.query_hostapis(current_host_api)['name']
        print(f"\n--- Host API: {host_api_name} ---")
        
    print(f"Device {i}: {dev['name']}")
    print(f"  Input Channels: {dev['max_input_channels']}")
    print(f"  Output Channels: {dev['max_output_channels']}")
    print(f"  Host API Name: {dev.get('hostapi_name', 'N/A')}")
    
print("\n" + "="*40)
print("Looking for Loopback devices (WASAPI)...")
for i, dev in enumerate(devices):
    if 'wasapi' in sd.query_hostapis(dev['hostapi'])['name'].lower() and 'loopback' in dev['name'].lower():
        print(f"✅ Found Loopback: Device {i} - {dev['name']}")
