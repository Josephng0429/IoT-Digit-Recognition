package com.iot.digitrecognition;

import android.content.SharedPreferences;
import android.os.Bundle;
import android.widget.Button;
import android.widget.EditText;
import android.widget.TextView;
import android.widget.Toast;

import androidx.appcompat.app.AppCompatActivity;

import org.json.JSONObject;

/** Settings screen for changing the server URL. */
public class SettingsActivity extends AppCompatActivity {

    private EditText etServerUrl;
    private Button btnSave, btnTest;
    private TextView tvTestResult;

    private static final String PREFS_NAME = "DigitRecognitionPrefs";
    private static final String PREF_SERVER_URL = "server_url";
    private static final String DEFAULT_SERVER_URL = "http://10.0.2.2:5000";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_settings);

        etServerUrl = findViewById(R.id.etServerUrl);
        btnSave = findViewById(R.id.btnSaveSettings);
        btnTest = findViewById(R.id.btnTestConnection);
        tvTestResult = findViewById(R.id.tvTestResult);

        // Load saved URL
        SharedPreferences prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        String savedUrl = prefs.getString(PREF_SERVER_URL, DEFAULT_SERVER_URL);
        etServerUrl.setText(savedUrl);

        // Save button
        btnSave.setOnClickListener(v -> {
            String url = etServerUrl.getText().toString().trim();
            if (url.isEmpty()) {
                url = DEFAULT_SERVER_URL;
            }
            // Remove trailing slash
            if (url.endsWith("/")) {
                url = url.substring(0, url.length() - 1);
            }
            prefs.edit().putString(PREF_SERVER_URL, url).apply();
            Toast.makeText(this, "Server URL saved!", Toast.LENGTH_SHORT).show();
            finish();
        });

        // Test connection button
        btnTest.setOnClickListener(v -> {
            String url = etServerUrl.getText().toString().trim();
            if (url.isEmpty()) url = DEFAULT_SERVER_URL;
            if (url.endsWith("/")) url = url.substring(0, url.length() - 1);

            tvTestResult.setText("Testing...");
            tvTestResult.setTextColor(0xFF888888);

            ApiService testService = new ApiService(url);
            testService.checkHealth(new ApiService.ApiCallback() {
                @Override
                public void onSuccess(JSONObject response) {
                    tvTestResult.setText("Connected! Server is running.");
                    tvTestResult.setTextColor(0xFF4CAF50);
                }

                @Override
                public void onError(String errorMessage) {
                    tvTestResult.setText("Connection failed: " + errorMessage);
                    tvTestResult.setTextColor(0xFFF44336);
                }
            });
        });
    }
}
