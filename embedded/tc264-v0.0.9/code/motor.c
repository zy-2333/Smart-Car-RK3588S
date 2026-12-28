#include "motor.h"

void motor_init(void){
    gpio_init(MOTOR_LEFT_DIR_PIN, GPO, GPIO_LOW, GPO_PUSH_PULL);
    gpio_init(MOTOR_RIGHT_DIR_PIN, GPO, GPIO_HIGH, GPO_PUSH_PULL);
    pwm_init(MOTOR_LEFT_PWM_CH, 17000, 0);
    pwm_init(MOTOR_RIGHT_PWM_CH, 17000, 0);
}

void motor_control(float32 left_duty, float32 right_duty){
    if(left_duty > MOTOR_DUTY_THRESHOLD){
        left_duty = MOTOR_DUTY_THRESHOLD;
    }
    else if(left_duty < -MOTOR_DUTY_THRESHOLD){
        left_duty = -MOTOR_DUTY_THRESHOLD;
    }
    if(right_duty > MOTOR_DUTY_THRESHOLD){
        right_duty = MOTOR_DUTY_THRESHOLD;
    }
    else if(right_duty < -MOTOR_DUTY_THRESHOLD){
        right_duty = -MOTOR_DUTY_THRESHOLD;
    }
    if(left_duty >= 0){
        gpio_set_level(MOTOR_LEFT_DIR_PIN, GPIO_LOW);
        pwm_set_duty(MOTOR_LEFT_PWM_CH, left_duty);
    }
    else{
        gpio_set_level(MOTOR_LEFT_DIR_PIN, GPIO_HIGH);
        pwm_set_duty(MOTOR_LEFT_PWM_CH, -left_duty);
    }
    if(right_duty >= 0){
        gpio_set_level(MOTOR_RIGHT_DIR_PIN, GPIO_HIGH);
        pwm_set_duty(MOTOR_RIGHT_PWM_CH, right_duty);
    }
    else{
        gpio_set_level(MOTOR_RIGHT_DIR_PIN, GPIO_LOW);
        pwm_set_duty(MOTOR_RIGHT_PWM_CH, -right_duty);
    }
}
