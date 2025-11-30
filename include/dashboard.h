#ifndef DASHBOARD_H
#define DASHBOARD_H

#include <string>

class Dashboard {
public:
    static void showGPUInfo();
    static void showMainMenu();
    static int getUserChoice();
    static void showStageMenu();
    static void clearScreen();
    static void pressEnterToContinue();
};

#endif