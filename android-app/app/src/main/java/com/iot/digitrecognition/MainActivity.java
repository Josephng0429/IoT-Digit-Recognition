package com.iot.digitrecognition;

import android.content.Intent;
import android.content.SharedPreferences;
import android.os.Bundle;
import android.view.View;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import androidx.appcompat.app.AppCompatActivity;

import org.json.JSONObject;

import java.util.UUID;

/** Main screen - handles drawing, prediction, corrections, and retraining. */
public class MainActivity extends AppCompatActivity {

    // UI Components
    private DrawingView drawingView;
    private TextView tvDrawHint, tvPrediction, tvConfidence, tvMessage;
    private TextView tvServerStatus, tvDeviceId;
    private View statusDot;
    private LinearLayout resultPanel;
    private Button btnClear, btnPredict, btnCorrect, btnRetrain;
    private ImageButton btnSettings;
    private Spinner spinnerCorrection;
    private ProgressBar progressBar;

    // Services
    private ApiService apiService;
    private String deviceId;
    private String lastBase64Image; // Store last image for correction

    // Default server URL (10.0.2.2 is host machine from Android emulator)
    private static final String DEFAULT_SERVER_URL = "http://10.0.2.2:5000";
    private static final String PREFS_NAME = "DigitRecognitionPrefs";
    private static final String PREF_SERVER_URL = "server_url";
    private static final String PREF_DEVICE_ID = "device_id";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        initDeviceId();
        initViews();
        initApiService();
        setupListeners();
        checkServerConnection();
    }

    @Override
    protected void onResume() {
        super.onResume();
        // Reload server URL in case it was changed in settings
        String savedUrl = getPrefs().getString(PREF_SERVER_URL, DEFAULT_SERVER_URL);
        apiService.setServerUrl(savedUrl);
        checkServerConnection();
    }

    private void initDeviceId() {
        SharedPreferences prefs = getPrefs();
        deviceId = prefs.getString(PREF_DEVICE_ID, null);
        if (deviceId == null) {
            // Generate a unique device ID for this installation
            deviceId = "device_" + UUID.randomUUID().toString().substring(0, 8);
            prefs.edit().putString(PREF_DEVICE_ID, deviceId).apply();
        }
    }

    private void initViews() {
        drawingView = findViewById(R.id.drawingView);
        tvDrawHint = findViewById(R.id.tvDrawHint);
        tvPrediction = findViewById(R.id.tvPrediction);
        tvConfidence = findViewById(R.id.tvConfidence);
        tvMessage = findViewById(R.id.tvMessage);
        tvServerStatus = findViewById(R.id.tvServerStatus);
        tvDeviceId = findViewById(R.id.tvDeviceId);
        statusDot = findViewById(R.id.statusDot);
        resultPanel = findViewById(R.id.resultPanel);
        btnClear = findViewById(R.id.btnClear);
        btnPredict = findViewById(R.id.btnPredict);
        btnCorrect = findViewById(R.id.btnCorrect);
        btnRetrain = findViewById(R.id.btnRetrain);
        btnSettings = findViewById(R.id.btnSettings);
        spinnerCorrection = findViewById(R.id.spinnerCorrection);
        progressBar = findViewById(R.id.progressBar);

        // Set device ID display
        tvDeviceId.setText("Device ID: " + deviceId);

        // Setup correction spinner (digits 0-9)
        String[] digits = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
        ArrayAdapter<String> adapter = new ArrayAdapter<>(
                this, android.R.layout.simple_spinner_item, digits);
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        spinnerCorrection.setAdapter(adapter);
    }

    private void initApiService() {
        String savedUrl = getPrefs().getString(PREF_SERVER_URL, DEFAULT_SERVER_URL);
        apiService = new ApiService(savedUrl);
    }

    private void setupListeners() {
        // Hide hint when user starts drawing
        drawingView.setOnDrawListener(() ->
                tvDrawHint.setVisibility(View.GONE)
        );

        // Clear button
        btnClear.setOnClickListener(v -> {
            drawingView.clear();
            tvDrawHint.setVisibility(View.VISIBLE);
            resultPanel.setVisibility(View.GONE);
            tvMessage.setText("");
        });

        // Predict button - sends image to cloud
        btnPredict.setOnClickListener(v -> {
            if (!drawingView.hasDrawing()) {
                Toast.makeText(this, "Please draw a digit first!", Toast.LENGTH_SHORT).show();
                return;
            }
            performPrediction();
        });

        // Correction button - sends correction to cloud
        btnCorrect.setOnClickListener(v -> submitCorrection());

        // Retrain button - triggers online model updating
        btnRetrain.setOnClickListener(v -> triggerRetrain());

        // Settings button
        btnSettings.setOnClickListener(v -> {
            Intent intent = new Intent(this, SettingsActivity.class);
            startActivity(intent);
        });
    }

    /**
     * Send the drawn image to the cloud server for prediction.
     * Implements: IoT device → Cloud communication (sending user input)
     * and Cloud → IoT device communication (receiving inference result)
     */
    private void performPrediction() {
        showLoading(true);
        tvMessage.setText("Sending to cloud server...");

        // Get the drawing as base64 (this is the user input from touch screen)
        lastBase64Image = drawingView.getBase64Image();

        // Send to cloud server for inference
        apiService.predict(lastBase64Image, deviceId, new ApiService.ApiCallback() {
            @Override
            public void onSuccess(JSONObject response) {
                showLoading(false);
                try {
                    int prediction = response.getInt("prediction");
                    double confidence = response.getDouble("confidence");
                    String timestamp = response.getString("timestamp");

                    // Display inference result on screen (real-time display)
                    tvPrediction.setText(String.valueOf(prediction));
                    tvConfidence.setText(String.format("Confidence: %.1f%%", confidence * 100));
                    resultPanel.setVisibility(View.VISIBLE);

                    tvMessage.setText("Predicted at " + timestamp);

                    // Pre-select the predicted digit in correction spinner
                    spinnerCorrection.setSelection(prediction);

                } catch (Exception e) {
                    tvMessage.setText("Error parsing response");
                }
            }

            @Override
            public void onError(String errorMessage) {
                showLoading(false);
                tvMessage.setText("Error: " + errorMessage);
                Toast.makeText(MainActivity.this,
                        "Prediction failed: " + errorMessage, Toast.LENGTH_LONG).show();
            }
        });
    }

    /**
     * Submit a correction for online model updating.
     * Sends the image + correct label to the cloud for retraining.
     */
    private void submitCorrection() {
        if (lastBase64Image == null) {
            Toast.makeText(this, "No image to correct", Toast.LENGTH_SHORT).show();
            return;
        }

        int correctLabel = spinnerCorrection.getSelectedItemPosition();
        showLoading(true);
        tvMessage.setText("Submitting correction...");

        apiService.submitCorrection(lastBase64Image, correctLabel, deviceId,
                new ApiService.ApiCallback() {
                    @Override
                    public void onSuccess(JSONObject response) {
                        showLoading(false);
                        try {
                            int totalCorrections = response.getInt("total_corrections");
                            tvMessage.setText("Correction saved! Total corrections: " + totalCorrections);
                            Toast.makeText(MainActivity.this,
                                    "Correction submitted successfully!", Toast.LENGTH_SHORT).show();
                        } catch (Exception e) {
                            tvMessage.setText("Correction saved!");
                        }
                    }

                    @Override
                    public void onError(String errorMessage) {
                        showLoading(false);
                        tvMessage.setText("Error: " + errorMessage);
                    }
                });
    }

    /**
     * Trigger model retraining on the cloud server (online model updating).
     */
    private void triggerRetrain() {
        showLoading(true);
        tvMessage.setText("Triggering model retraining...");

        apiService.retrain(new ApiService.ApiCallback() {
            @Override
            public void onSuccess(JSONObject response) {
                showLoading(false);
                try {
                    String status = response.getString("status");
                    int count = response.optInt("corrections_count", 0);
                    tvMessage.setText("Retraining started with " + count + " corrections!");
                    Toast.makeText(MainActivity.this,
                            "Model retraining in progress!", Toast.LENGTH_LONG).show();
                } catch (Exception e) {
                    tvMessage.setText("Retraining started!");
                }
            }

            @Override
            public void onError(String errorMessage) {
                showLoading(false);
                tvMessage.setText("Error: " + errorMessage);
            }
        });
    }

    /**
     * Check if the server is reachable.
     */
    private void checkServerConnection() {
        apiService.checkHealth(new ApiService.ApiCallback() {
            @Override
            public void onSuccess(JSONObject response) {
                statusDot.setBackgroundResource(R.drawable.status_dot_green);
                tvServerStatus.setText("  Server: Connected");
            }

            @Override
            public void onError(String errorMessage) {
                statusDot.setBackgroundResource(R.drawable.status_dot_red);
                tvServerStatus.setText("  Server: Not Connected");
            }
        });
    }

    private void showLoading(boolean show) {
        progressBar.setVisibility(show ? View.VISIBLE : View.GONE);
        btnPredict.setEnabled(!show);
        btnCorrect.setEnabled(!show);
        btnRetrain.setEnabled(!show);
    }

    private SharedPreferences getPrefs() {
        return getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
    }
}
