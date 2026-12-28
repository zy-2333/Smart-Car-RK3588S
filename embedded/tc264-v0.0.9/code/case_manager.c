#include "zf_common_headfile.h"

extern float32 target_v;
extern int16_t target_yaw;

void case_init(case_manager_t *case_manager){
    case_manager->now_state = CASE_STATE_WAITING;
    case_manager->refresh_timer = 0;
}

void case_manage(case_manager_t *case_manager){
    switch(case_manager->now_state){
        case CASE_STATE_RUNNING:
            case_manager->refresh_timer--;
            if( case_manager->refresh_timer <= 0){
                case_manager->now_state = CASE_STATE_WAITING;
                case_manager->refresh_timer = 0;
                target_v = 0;
                target_yaw = 0;
                servo_motor_control(0);
                motor_control(0, 0);
            }
            break;

        case CASE_STATE_WAITING:
            case_manager->refresh_timer = 0;
            target_v = 0;
            target_yaw = 0;
            servo_motor_control(0);
            motor_control(0, 0);
            break;

        case CASE_STATE_PARKING:

            break;

        default:
            case_manager->now_state = CASE_STATE_WAITING;
            break;
    }
}
