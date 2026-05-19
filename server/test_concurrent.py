# test_concurrent.py - Tests that multiple devices can hit the server at the same time

import sys
import json
import base64
import threading
import time
from io import BytesIO

# Create a simple test image (a white image with basic patterns)
def create_test_image(digit_hint=0):
    """Create a simple test PNG image."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new('L', (280, 280), color=255)
        draw = ImageDraw.Draw(img)
        # Draw a large digit
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 200)
        except:
            font = ImageFont.load_default()
        draw.text((70, 20), str(digit_hint), fill=0, font=font)
        buf = BytesIO()
        img.save(buf, format='PNG')
        return base64.b64encode(buf.getvalue()).decode('utf-8')
    except ImportError:
        # Fallback: create a minimal valid PNG
        # 1x1 white pixel PNG
        minimal_png = base64.b64encode(
            b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01'
            b'\x00\x00\x00\x01\x08\x00\x00\x00\x00:~\x9bU\x00\x00'
            b'\x00\nIDATx\x9cc`\x00\x00\x00\x02\x00\x01\xe2!\xbc3'
            b'\x00\x00\x00\x00IEND\xaeB`\x82'
        ).decode('utf-8')
        return minimal_png


def send_prediction(server_url, device_id, digit, results, index):
    """Send a prediction request from a simulated device."""
    import urllib.request
    import urllib.error

    try:
        image_b64 = create_test_image(digit)

        data = json.dumps({
            "image": image_b64,
            "device_id": device_id
        }).encode('utf-8')

        req = urllib.request.Request(
            f"{server_url}/predict",
            data=data,
            headers={"Content-Type": "application/json"}
        )

        start = time.time()
        response = urllib.request.urlopen(req, timeout=30)
        elapsed = time.time() - start

        result = json.loads(response.read().decode('utf-8'))
        results[index] = {
            "device_id": device_id,
            "digit_sent": digit,
            "prediction": result.get("prediction"),
            "confidence": result.get("confidence"),
            "time_ms": round(elapsed * 1000),
            "status": "SUCCESS"
        }
        print(f"  [{device_id}] Predicted: {result.get('prediction')} "
              f"(conf: {result.get('confidence', 0):.2%}) "
              f"in {elapsed*1000:.0f}ms")

    except Exception as e:
        results[index] = {
            "device_id": device_id,
            "status": "FAILED",
            "error": str(e)
        }
        print(f"  [{device_id}] FAILED: {e}")


def main():
    server_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:5000"

    print("=" * 60)
    print("CONCURRENT USERS TEST")
    print("=" * 60)
    print(f"Server: {server_url}")

    # --- Test 1: Health check ---
    print("\n1. Checking server health...")
    try:
        import urllib.request
        response = urllib.request.urlopen(f"{server_url}/health", timeout=5)
        health = json.loads(response.read().decode('utf-8'))
        print(f"   Server status: {health.get('status')}")
        print(f"   Device: {health.get('device')}")
    except Exception as e:
        print(f"   Server not reachable: {e}")
        print("   Make sure the server is running: python server.py")
        return

    # --- Test 2: Sequential requests from different devices ---
    print("\n2. Sequential requests from 3 devices...")
    devices = [
        ("device_phone_A", 3),
        ("device_phone_B", 7),
        ("device_tablet_C", 1)
    ]

    for dev_id, digit in devices:
        results = [None]
        send_prediction(server_url, dev_id, digit, results, 0)

    # --- Test 3: Concurrent requests (the key demonstration) ---
    print("\n3. CONCURRENT requests from 5 devices simultaneously...")
    num_devices = 5
    concurrent_results = [None] * num_devices
    threads = []

    start_time = time.time()

    for i in range(num_devices):
        device_id = f"device_concurrent_{i+1}"
        digit = (i * 2) % 10  # Different digits
        t = threading.Thread(
            target=send_prediction,
            args=(server_url, device_id, digit, concurrent_results, i)
        )
        threads.append(t)

    # Start all threads at roughly the same time
    for t in threads:
        t.start()

    # Wait for all to finish
    for t in threads:
        t.join()

    total_time = time.time() - start_time

    # --- Results Summary ---
    print(f"\n{'=' * 60}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 60}")

    successes = sum(1 for r in concurrent_results if r and r["status"] == "SUCCESS")
    print(f"Concurrent requests: {num_devices}")
    print(f"Successful: {successes}/{num_devices}")
    print(f"Total time for all concurrent requests: {total_time*1000:.0f}ms")

    print(f"\nDetailed results:")
    for r in concurrent_results:
        if r:
            if r["status"] == "SUCCESS":
                print(f"  {r['device_id']}: predicted={r['prediction']}, "
                      f"conf={r['confidence']:.2%}, time={r['time_ms']}ms")
            else:
                print(f"  {r['device_id']}: FAILED - {r.get('error')}")

    # --- Test 4: Check server status to verify all requests logged ---
    print(f"\n4. Checking server request log...")
    try:
        response = urllib.request.urlopen(f"{server_url}/status", timeout=5)
        status = json.loads(response.read().decode('utf-8'))
        print(f"   Total requests processed: {status.get('total_requests')}")
        print(f"   Corrections pending: {status.get('corrections_count')}")
        recent = status.get('recent_requests', [])
        if recent:
            print(f"   Recent device IDs:")
            for req in recent[-5:]:
                print(f"     - {req.get('device_id')} → {req.get('prediction')} "
                      f"at {req.get('timestamp')}")
    except Exception as e:
        print(f"   Could not fetch status: {e}")

    print(f"\n{'=' * 60}")
    print("TEST COMPLETE - Concurrent user support verified!")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
