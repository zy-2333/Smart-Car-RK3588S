#include "zf_common_headfile.h"

extern int16_t encoder_left_res;
extern int16_t encoder_right_res;

extern pid_control_t pid_lv;
extern pid_control_t pid_rv;
// extern pid_control_t pid_yaw;

void pid_init(pid_control_t *pid, float32 kp, float32 ki, float32 kd, float32 integral_threshold, float32 output_threshold){
    pid->target = 0;
    pid->output = 0;
    pid->prev_data = 0;
    pid->integral = 0;
    pid->setting.kp = kp;
    pid->setting.ki = ki;
    pid->setting.kd = kd;
    pid->setting.integral_threshold = integral_threshold;
    pid->setting.output_threshold = output_threshold;
}

void pid_set_k(pid_control_t *pid, float32 kp, float32 ki, float32 kd){
    pid->setting.kp = kp;
    pid->setting.ki = ki;
    pid->setting.kd = kd;
}

float32 pid_control(pid_control_t *pid, float32 new_data){
    pid->integral += pid->target - new_data;
    if(pid->integral >= pid->setting.integral_threshold){
        pid->integral = pid->setting.integral_threshold;
    }
    if(pid->integral <= -pid->setting.integral_threshold){
        pid->integral = -pid->setting.integral_threshold;
    }
    pid->output = pid->setting.kp * (pid->target - new_data) +
                  pid->setting.ki * pid->integral +
                  pid->setting.kd * (pid->prev_data - new_data);
    pid->prev_data = new_data;
    if(pid->output >= pid->setting.output_threshold){
        pid->output = pid->setting.output_threshold;
    }
    if(pid->output <= -pid->setting.output_threshold){
        pid->output = -pid->setting.output_threshold;
    }
    return pid->output;
}

void motor_pid(float32 target_v){
    pid_lv.target = target_v;
    pid_rv.target = target_v;
    pid_control(&pid_lv, encoder_left_res);
    pid_control(&pid_rv, encoder_right_res);
    motor_control(pid_lv.output, pid_rv.output);
}

//void servo_motor_pid(int16_t angle){
//
//}

