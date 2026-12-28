#include "servo_motor.h"

void servo_motor_init(void){
    pwm_init(SERVO_MOTOR_PWM_CH, 50, SERVO_MOTOR_MID);
}

void servo_motor_control(int16_t angle){
    int16_t duty = SERVO_MOTOR_MID - angle;
    if(duty >= SERVO_MOTOR_LEFT){
        duty = SERVO_MOTOR_LEFT;
    }
    else if(duty <= SERVO_MOTOR_RIGHT){
        duty = SERVO_MOTOR_RIGHT;
    }
    pwm_set_duty(SERVO_MOTOR_PWM_CH, duty);
}
