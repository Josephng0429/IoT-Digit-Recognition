package com.iot.digitrecognition;

import android.os.Handler;
import android.os.Looper;

import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Handles all HTTP requests to the Flask server. */
public class ApiService {

    private String serverUrl;
    private final ExecutorService executor;
    private final Handler mainHandler;

    /**
     * Callback interface for API responses.
     */
    public interface ApiCallback {
        void onSuccess(JSONObject response);
        void onError(String errorMessage);
    }

    public ApiService(String serverUrl) {
        this.serverUrl = serverUrl;
        this.executor = Executors.newFixedThreadPool(3); // Support concurrent requests
        this.mainHandler = new Handler(Looper.getMainLooper());
    }

    public void setServerUrl(String url) {
        this.serverUrl = url;
    }

    public String getServerUrl() {
        return serverUrl;
    }

    /**
     * Check server health.
     */
    public void checkHealth(ApiCallback callback) {
        executor.execute(() -> {
            try {
                JSONObject response = doGet(serverUrl + "/health");
                mainHandler.post(() -> callback.onSuccess(response));
            } catch (Exception e) {
                mainHandler.post(() -> callback.onError(e.getMessage()));
            }
        });
    }

    /**
     * Send drawn image to cloud server for prediction.
     * This implements: "Send user input from mobile app to cloud for inference"
     * and "Send inference result from cloud to mobile app"
     */
    public void predict(String base64Image, String deviceId, ApiCallback callback) {
        executor.execute(() -> {
            try {
                JSONObject body = new JSONObject();
                body.put("image", base64Image);
                body.put("device_id", deviceId);

                JSONObject response = doPost(serverUrl + "/predict", body);
                mainHandler.post(() -> callback.onSuccess(response));
            } catch (Exception e) {
                mainHandler.post(() -> callback.onError(e.getMessage()));
            }
        });
    }

    /**
     * Submit a correction for online model updating.
     * Sends the image and the correct label to the cloud.
     */
    public void submitCorrection(String base64Image, int correctLabel, String deviceId, ApiCallback callback) {
        executor.execute(() -> {
            try {
                JSONObject body = new JSONObject();
                body.put("image", base64Image);
                body.put("correct_label", correctLabel);
                body.put("device_id", deviceId);

                JSONObject response = doPost(serverUrl + "/correct", body);
                mainHandler.post(() -> callback.onSuccess(response));
            } catch (Exception e) {
                mainHandler.post(() -> callback.onError(e.getMessage()));
            }
        });
    }

    /**
     * Trigger model retraining on the cloud server.
     */
    public void retrain(ApiCallback callback) {
        executor.execute(() -> {
            try {
                JSONObject body = new JSONObject();
                JSONObject response = doPost(serverUrl + "/retrain", body);
                mainHandler.post(() -> callback.onSuccess(response));
            } catch (Exception e) {
                mainHandler.post(() -> callback.onError(e.getMessage()));
            }
        });
    }

    /**
     * Get server status (for demonstrating concurrent users).
     */
    public void getStatus(ApiCallback callback) {
        executor.execute(() -> {
            try {
                JSONObject response = doGet(serverUrl + "/status");
                mainHandler.post(() -> callback.onSuccess(response));
            } catch (Exception e) {
                mainHandler.post(() -> callback.onError(e.getMessage()));
            }
        });
    }

    // HTTP helpers

    private JSONObject doPost(String urlString, JSONObject body) throws Exception {
        URL url = new URL(urlString);
        HttpURLConnection conn = (HttpURLConnection) url.openConnection();
        conn.setRequestMethod("POST");
        conn.setRequestProperty("Content-Type", "application/json");
        conn.setDoOutput(true);
        conn.setConnectTimeout(10000);
        conn.setReadTimeout(30000);

        // Send request body
        try (OutputStream os = conn.getOutputStream()) {
            byte[] input = body.toString().getBytes(StandardCharsets.UTF_8);
            os.write(input, 0, input.length);
        }

        // Read response
        int responseCode = conn.getResponseCode();
        BufferedReader reader;
        if (responseCode >= 200 && responseCode < 300) {
            reader = new BufferedReader(new InputStreamReader(conn.getInputStream()));
        } else {
            reader = new BufferedReader(new InputStreamReader(conn.getErrorStream()));
        }

        StringBuilder response = new StringBuilder();
        String line;
        while ((line = reader.readLine()) != null) {
            response.append(line);
        }
        reader.close();
        conn.disconnect();

        JSONObject jsonResponse = new JSONObject(response.toString());

        if (responseCode < 200 || responseCode >= 300) {
            String error = jsonResponse.optString("error", "Server error: " + responseCode);
            throw new Exception(error);
        }

        return jsonResponse;
    }

    private JSONObject doGet(String urlString) throws Exception {
        URL url = new URL(urlString);
        HttpURLConnection conn = (HttpURLConnection) url.openConnection();
        conn.setRequestMethod("GET");
        conn.setConnectTimeout(5000);
        conn.setReadTimeout(10000);

        int responseCode = conn.getResponseCode();
        BufferedReader reader = new BufferedReader(
                new InputStreamReader(conn.getInputStream()));

        StringBuilder response = new StringBuilder();
        String line;
        while ((line = reader.readLine()) != null) {
            response.append(line);
        }
        reader.close();
        conn.disconnect();

        return new JSONObject(response.toString());
    }
}
