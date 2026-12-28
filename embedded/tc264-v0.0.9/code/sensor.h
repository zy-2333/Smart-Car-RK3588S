#ifndef _SENSOR_H_
#define _SENSOR_H_

#include "zf_common_headfile.h"

#define ENCODER_LEFT    (TIM2_ENCODER)
#define ENCODER_LEFT_A  (TIM2_ENCODER_CH1_P33_7)
#define ENCODER_LEFT_B  (TIM2_ENCODER_CH2_P33_6)

#define ENCODER_RIGHT   (TIM4_ENCODER)
#define ENCODER_RIGHT_A (TIM4_ENCODER_CH1_P02_8)
#define ENCODER_RIGHT_B (TIM4_ENCODER_CH2_P00_9)

#define ENCODER_DATA_TRANS (105)

extern int16_t encoder_left_res;
extern int16_t encoder_right_res;

extern int16 imu660ra_gyro_x, imu660ra_gyro_y, imu660ra_gyro_z;
extern int16 imu660ra_acc_x, imu660ra_acc_y, imu660ra_acc_z;

extern self_localization_t localization;

#endif
