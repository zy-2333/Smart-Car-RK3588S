#include <opencv2/imgproc.hpp>

#include "apriltag_localization/visualization.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>

namespace {

std::string formatPointText(double x, double y)
{
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << "(" << x << ", " << y << ")";
    return oss.str();
}

cv::Point toImagePoint(double x, double y)
{
    return cv::Point(cvRound(x), cvRound(y));
}

}

cv::Mat renderCombinedView(
    const cv::Mat& originalImage,
    const std::vector<apriltag_detection_t>& detections,
    const VehiclePose& measuredPose,
    const VehiclePose& fusedPose,
    bool usedPrediction,
    double detectionFps,
    double fusedFps,
    const MapperOptions& options
)
{
    const int panelWidth = 640;
    const int panelHeight = 480;
    const int margin = 45;

    cv::Mat detectionDisplay;
    if (originalImage.empty()) {
        detectionDisplay = cv::Mat(panelHeight, panelWidth, CV_8UC3, cv::Scalar(245, 245, 245));
    } else if (originalImage.channels() == 1) {
        cv::cvtColor(originalImage, detectionDisplay, cv::COLOR_GRAY2BGR);
    } else {
        detectionDisplay = originalImage.clone();
    }

    for (const auto& detection : detections)
    {
        for (int i = 0; i < 4; i++)
        {
            cv::line(detectionDisplay,
                     toImagePoint(detection.p[i][0], detection.p[i][1]),
                     toImagePoint(detection.p[(i + 1) % 4][0], detection.p[(i + 1) % 4][1]),
                     cv::Scalar(0, 255, 0),
                     2
            );
        }

        const std::string tagLabel = "ID " + std::to_string(detection.id);
        cv::putText(detectionDisplay,
                    tagLabel,
                    cv::Point(static_cast<int>(detection.c[0]) + 6, static_cast<int>(detection.c[1]) - 6),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.5,
                    cv::Scalar(40, 200, 40),
                    1,
                    cv::LINE_AA);
    }

    cv::Mat detectionPanel(panelHeight, panelWidth, CV_8UC3, cv::Scalar(245, 245, 245));
    if (!detectionDisplay.empty() && detectionDisplay.cols > 0 && detectionDisplay.rows > 0) {
        const int titleBarHeight = 34;
        const int fitWidth = panelWidth;
        const int fitHeight = panelHeight - titleBarHeight;

        const double scale = (std::min)(
            static_cast<double>(fitWidth) / static_cast<double>(detectionDisplay.cols),
            static_cast<double>(fitHeight) / static_cast<double>(detectionDisplay.rows)
        );

        const int drawWidth = (std::max)(1, static_cast<int>(std::round(detectionDisplay.cols * scale)));
        const int drawHeight = (std::max)(1, static_cast<int>(std::round(detectionDisplay.rows * scale)));

        cv::Mat resizedDetection;
        cv::resize(detectionDisplay, resizedDetection, cv::Size(drawWidth, drawHeight), 0, 0, cv::INTER_AREA);

        const int offsetX = (fitWidth - drawWidth) / 2;
        const int offsetY = titleBarHeight + (fitHeight - drawHeight) / 2;
        resizedDetection.copyTo(detectionPanel(cv::Rect(offsetX, offsetY, drawWidth, drawHeight)));
    }
    // cv::putText(detectionPanel,
    //             "Detection",
    //             cv::Point(14, 28),
    //             cv::FONT_HERSHEY_SIMPLEX,
    //             0.75,
    //             cv::Scalar(40, 40, 40),
    //             2,
    //             cv::LINE_AA);

    auto formatFpsText = [](double fps) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1) << fps;
        return oss.str();
    };

    cv::Mat canvas(panelHeight, panelWidth, CV_8UC3, cv::Scalar(255, 255, 255));
    if (options.referencePoints.empty()) {
        cv::putText(canvas,
                    "Coordinate map: no reference points",
                    cv::Point(14, 28),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.65,
                    cv::Scalar(40, 40, 40),
                    2,
                    cv::LINE_AA);
        cv::putText(canvas,
                "Detect FPS: " + formatFpsText(detectionFps),
                cv::Point(14, panelHeight - 40),
                cv::FONT_HERSHEY_SIMPLEX,
                0.55,
                cv::Scalar(180, 60, 30),
                1,
                cv::LINE_AA);
        cv::putText(canvas,
                "Fused FPS: " + formatFpsText(fusedFps),
                cv::Point(14, panelHeight - 14),
                cv::FONT_HERSHEY_SIMPLEX,
                0.55,
                cv::Scalar(40, 40, 180),
                1,
                cv::LINE_AA);

        cv::Mat combined(panelHeight * 2, panelWidth, CV_8UC3, cv::Scalar(245, 245, 245));
        detectionPanel.copyTo(combined(cv::Rect(0, 0, panelWidth, panelHeight)));
        canvas.copyTo(combined(cv::Rect(0, panelHeight, panelWidth, panelHeight)));
        cv::line(combined,
                 cv::Point(0, panelHeight),
                 cv::Point(panelWidth - 1, panelHeight),
                 cv::Scalar(210, 210, 210),
                 2);
        return combined;
    }

    double maxX = 0.0;
    double maxY = 0.0;

    for (const auto& referencePoint : options.referencePoints) {
        maxX = (std::max)(maxX, static_cast<double>(referencePoint.realCoord.x));
        maxY = (std::max)(maxY, static_cast<double>(referencePoint.realCoord.y));
    }

    if (measuredPose.valid) {
        maxX = (std::max)(maxX, measuredPose.x);
        maxY = (std::max)(maxY, measuredPose.y);
    }
    if (fusedPose.valid) {
        maxX = (std::max)(maxX, fusedPose.x);
        maxY = (std::max)(maxY, fusedPose.y);
    }

    if (maxX < 1e-6) {
        maxX = 1.0;
    }
    if (maxY < 1e-6) {
        maxY = 1.0;
    }

    const double paddingScale = 1.15;
    maxX *= paddingScale;
    maxY *= paddingScale;

    const int usableWidth = panelWidth - 2 * margin;
    const int usableHeight = panelHeight - 2 * margin;
    const double pixelsPerUnit = (std::min)(
        static_cast<double>(usableWidth) / maxX,
        static_cast<double>(usableHeight) / maxY
    );

    auto worldToCanvas = [&](double worldX, double worldY) {
        const double clampedX = std::clamp(worldX, 0.0, maxX);
        const double clampedY = std::clamp(worldY, 0.0, maxY);

        const int x = panelWidth - margin - static_cast<int>(std::round(clampedX * pixelsPerUnit));
        const int y = panelHeight - margin - static_cast<int>(std::round(clampedY * pixelsPerUnit));
        return cv::Point(x, y);
    };

    const cv::Point origin = worldToCanvas(0.0, 0.0);
    const cv::Point xAxisEnd = worldToCanvas(maxX, 0.0);
    const cv::Point yAxisEnd = worldToCanvas(0.0, maxY);

    const int mapWidthPx = static_cast<int>(std::round(maxX * pixelsPerUnit));
    const int mapHeightPx = static_cast<int>(std::round(maxY * pixelsPerUnit));
    cv::Rect mapRect(
        panelWidth - margin - mapWidthPx,
        panelHeight - margin - mapHeightPx,
        mapWidthPx,
        mapHeightPx
    );

    cv::rectangle(canvas, mapRect, cv::Scalar(220, 220, 220), 2);

    cv::putText(canvas,
                "Detect FPS: " + formatFpsText(detectionFps),
                cv::Point(14, 24),
                cv::FONT_HERSHEY_SIMPLEX,
                0.55,
                cv::Scalar(255, 0, 0),
                1,
                cv::LINE_AA);
    cv::putText(canvas,
                "Fused FPS: " + formatFpsText(fusedFps),
                cv::Point(14, 46),
                cv::FONT_HERSHEY_SIMPLEX,
                0.55,
                cv::Scalar(0, 0, 255),
                1,
                cv::LINE_AA);

    // cv::putText(canvas,
    //             "Coordinate map (origin: bottom-right, +X: left, +Y: up)",
    //             cv::Point(14, 28),
    //             cv::FONT_HERSHEY_SIMPLEX,
    //             0.55,
    //             cv::Scalar(40, 40, 40),
    //             1,
    //             cv::LINE_AA);

    // cv::arrowedLine(canvas, origin, xAxisEnd, cv::Scalar(150, 150, 150), 2, cv::LINE_AA, 0, 0.03);
    // cv::arrowedLine(canvas, origin, yAxisEnd, cv::Scalar(150, 150, 150), 2, cv::LINE_AA, 0, 0.03);
    // cv::putText(canvas,
    //             "(0,0)",
    //             origin + cv::Point(-62, -12),
    //             cv::FONT_HERSHEY_SIMPLEX,
    //             0.45,
    //             cv::Scalar(120, 120, 120),
    //             1,
    //             cv::LINE_AA);
    // cv::putText(canvas,
    //             "X+",
    //             xAxisEnd + cv::Point(8, -8),
    //             cv::FONT_HERSHEY_SIMPLEX,
    //             0.55,
    //             cv::Scalar(120, 120, 120),
    //             2,
    //             cv::LINE_AA);
    // cv::putText(canvas,
    //             "Y+",
    //             yAxisEnd + cv::Point(-36, 18),
    //             cv::FONT_HERSHEY_SIMPLEX,
    //             0.55,
    //             cv::Scalar(120, 120, 120),
    //             2,
    //             cv::LINE_AA);

    for (const auto& referencePoint : options.referencePoints) {
        const cv::Point point = worldToCanvas(referencePoint.realCoord.x, referencePoint.realCoord.y);
        cv::circle(canvas, point, 7, cv::Scalar(255, 120, 0), cv::FILLED, cv::LINE_AA);

        const std::string label = "Ref " + std::to_string(referencePoint.id) + " "
            + formatPointText(referencePoint.realCoord.x, referencePoint.realCoord.y);
        cv::putText(canvas,
                    label,
                    point + cv::Point(10, -10),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.5,
                    cv::Scalar(90, 50, 20),
                    1,
                    cv::LINE_AA);
    }

    const double worldSpan = (std::max)(maxX, maxY);
    const double arrowLength = (std::max)(worldSpan * 0.08, 0.05);

    if (measuredPose.valid) {
        const cv::Point realCenter = worldToCanvas(measuredPose.x, measuredPose.y);
        cv::circle(canvas, realCenter, 8, cv::Scalar(255, 0, 0), cv::FILLED, cv::LINE_AA);
        const cv::Point realArrowEnd = worldToCanvas(
            measuredPose.x + std::cos(measuredPose.angle) * arrowLength,
            measuredPose.y + std::sin(measuredPose.angle) * arrowLength
        );
        cv::arrowedLine(canvas, realCenter, realArrowEnd, cv::Scalar(255, 0, 0), 2, cv::LINE_AA, 0, 0.25);
        cv::putText(canvas,
                    "Real " + formatPointText(measuredPose.x, measuredPose.y),
                    realCenter + cv::Point(10, -12),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.55,
                    cv::Scalar(180, 60, 20),
                    1,
                    cv::LINE_AA);
    }

    if (usedPrediction && fusedPose.valid) {
        const cv::Point predCenter = worldToCanvas(fusedPose.x, fusedPose.y);
        cv::circle(canvas, predCenter, 8, cv::Scalar(0, 0, 255), cv::FILLED, cv::LINE_AA);
        const cv::Point predArrowEnd = worldToCanvas(
            fusedPose.x + std::cos(fusedPose.angle) * arrowLength,
            fusedPose.y + std::sin(fusedPose.angle) * arrowLength
        );
        cv::arrowedLine(canvas, predCenter, predArrowEnd, cv::Scalar(0, 0, 255), 2, cv::LINE_AA, 0, 0.25);
        cv::putText(canvas,
                    "Pred " + formatPointText(fusedPose.x, fusedPose.y),
                    predCenter + cv::Point(10, 22),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.55,
                    cv::Scalar(0, 0, 180),
                    1,
                    cv::LINE_AA);
        cv::putText(canvas,
                    "Mode: Prediction",
                    cv::Point(14, panelHeight - 34),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.52,
                    cv::Scalar(0, 0, 180),
                    1,
                    cv::LINE_AA);
    } else if (measuredPose.valid) {
        cv::putText(canvas,
                    "Mode: Detection",
                    cv::Point(14, panelHeight - 34),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.52,
                    cv::Scalar(180, 60, 20),
                    1,
                    cv::LINE_AA);
    }

    const VehiclePose headingPose = usedPrediction ? fusedPose : measuredPose;
    if (headingPose.valid) {
        std::ostringstream angleText;
        angleText << std::fixed << std::setprecision(1) << headingPose.angle * 180.0 / CV_PI;
        const std::string headingPrefix = usedPrediction ? "Pred heading " : "Real heading ";
        cv::putText(canvas,
                    headingPrefix + angleText.str() + " deg",
                    cv::Point(14, panelHeight - 12),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.5,
                    cv::Scalar(40, 40, 40),
                    1,
                    cv::LINE_AA);
    } else {
        cv::putText(canvas,
                    "Vehicle not detected and cannot predict",
                    cv::Point(14, panelHeight - 12),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.5,
                    cv::Scalar(60, 60, 220),
                    1,
                    cv::LINE_AA);
    }

    cv::Mat combined(panelHeight * 2, panelWidth, CV_8UC3, cv::Scalar(245, 245, 245));
    detectionPanel.copyTo(combined(cv::Rect(0, 0, panelWidth, panelHeight)));
    canvas.copyTo(combined(cv::Rect(0, panelHeight, panelWidth, panelHeight)));
    cv::line(combined,
             cv::Point(0, panelHeight),
             cv::Point(panelWidth - 1, panelHeight),
             cv::Scalar(210, 210, 210),
             2);

    return combined;
}
