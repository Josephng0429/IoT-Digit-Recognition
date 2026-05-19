package com.iot.digitrecognition;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.util.AttributeSet;
import android.view.MotionEvent;
import android.view.View;

import java.io.ByteArrayOutputStream;
import android.util.Base64;

/** Canvas view where the user draws digits with their finger. */
public class DrawingView extends View {

    private Paint drawPaint;
    private Paint canvasPaint;
    private Path drawPath;
    private Canvas drawCanvas;
    private Bitmap canvasBitmap;
    private boolean hasDrawn = false;

    // Callback for when user starts drawing
    private OnDrawListener onDrawListener;

    public interface OnDrawListener {
        void onDrawStart();
    }

    public DrawingView(Context context, AttributeSet attrs) {
        super(context, attrs);
        init();
    }

    private void init() {
        drawPath = new Path();

        // Configure paint for thick, smooth strokes (like writing with a marker)
        drawPaint = new Paint();
        drawPaint.setColor(Color.BLACK);
        drawPaint.setAntiAlias(true);
        drawPaint.setStrokeWidth(40f);
        drawPaint.setStyle(Paint.Style.STROKE);
        drawPaint.setStrokeJoin(Paint.Join.ROUND);
        drawPaint.setStrokeCap(Paint.Cap.ROUND);

        canvasPaint = new Paint(Paint.DITHER_FLAG);
    }

    public void setOnDrawListener(OnDrawListener listener) {
        this.onDrawListener = listener;
    }

    @Override
    protected void onSizeChanged(int w, int h, int oldw, int oldh) {
        super.onSizeChanged(w, h, oldw, oldh);
        canvasBitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        drawCanvas = new Canvas(canvasBitmap);
        drawCanvas.drawColor(Color.WHITE);
    }

    @Override
    protected void onDraw(Canvas canvas) {
        canvas.drawBitmap(canvasBitmap, 0, 0, canvasPaint);
        canvas.drawPath(drawPath, drawPaint);
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        float touchX = event.getX();
        float touchY = event.getY();

        switch (event.getAction()) {
            case MotionEvent.ACTION_DOWN:
                if (!hasDrawn && onDrawListener != null) {
                    onDrawListener.onDrawStart();
                    hasDrawn = true;
                }
                drawPath.moveTo(touchX, touchY);
                break;
            case MotionEvent.ACTION_MOVE:
                drawPath.lineTo(touchX, touchY);
                break;
            case MotionEvent.ACTION_UP:
                drawCanvas.drawPath(drawPath, drawPaint);
                drawPath.reset();
                break;
            default:
                return false;
        }
        invalidate();
        return true;
    }

    /**
     * Clear the canvas for a new drawing.
     */
    public void clear() {
        drawCanvas.drawColor(Color.WHITE);
        drawPath.reset();
        hasDrawn = false;
        invalidate();
    }

    /**
     * Check if the user has drawn anything.
     */
    public boolean hasDrawing() {
        return hasDrawn;
    }

    /**
     * Get the current drawing as a Bitmap.
     */
    public Bitmap getBitmap() {
        return canvasBitmap;
    }

    /**
     * Get the drawing as a base64-encoded PNG string.
     * This is what gets sent to the cloud server.
     */
    public String getBase64Image() {
        // Create a copy and scale to a reasonable size for transmission
        Bitmap scaledBitmap = Bitmap.createScaledBitmap(canvasBitmap, 280, 280, true);
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        scaledBitmap.compress(Bitmap.CompressFormat.PNG, 100, baos);
        byte[] imageBytes = baos.toByteArray();
        return Base64.encodeToString(imageBytes, Base64.NO_WRAP);
    }
}
