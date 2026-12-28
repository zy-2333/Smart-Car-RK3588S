#include "sensor.h"

void encoder_init(void){
    encoder_quad_init(ENCODER_LEFT, ENCODER_LEFT_A, ENCODER_LEFT_B);
    encoder_clear_count(ENCODER_LEFT);
    encoder_quad_init(ENCODER_RIGHT, ENCODER_RIGHT_A, ENCODER_RIGHT_B);
    encoder_clear_count(ENCODER_RIGHT);
}

void encoder_get(void){
    encoder_left_res = encoder_get_count(ENCODER_LEFT);
    encoder_clear_count(ENCODER_LEFT);
    encoder_right_res = -encoder_get_count(ENCODER_RIGHT);
    encoder_clear_count(ENCODER_RIGHT);
}

float32 v_trans(int16_t data){
    return (float32)data / (float32)ENCODER_DATA_TRANS;
}

float32 yaw_trans(int16_t data){
    return (data / imu660ra_transition_factor[1]) * 0.01;
}

void yaw_integral(void){
    if(fabs(yaw_trans(imu660ra_gyro_z)) > 0.05){
        localization.yaw -= yaw_trans(imu660ra_gyro_z);
    }
}

void self_location(void){
    yaw_integral();
    float32 v = (v_trans(encoder_left_res) + v_trans(encoder_right_res)) / 2;
    localization.x += v * sin(localization.yaw * acos(-1) / 180) * 1;
    localization.y += v * cos(localization.yaw * acos(-1) / 180) * 1;
}
