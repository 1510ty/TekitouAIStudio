package com.mc1510ty.TekitouAIStudio;

import java.util.Objects;
import java.util.Scanner;

public class getValueSystemIn {

    private final Scanner scanner;

    public getValueSystemIn(Scanner scanner) {
        this.scanner = scanner;
    }

    public long getLongRangeScanner(String message, int range1, int range2) {
        long interger;
        while (true) {
            interger = getLongScanner(message);
            if (interger >= range1 && interger <= range2) {
                break;
            }
            IO.println(range1 + "～" + range2 + "の範囲でお願いします");
        }
        return interger;
    }

    public long getLongScanner(String message) {
        long suuti;
        while (true) {
            String str = taiwa(message);
            try {
                suuti = Integer.parseInt(str);
                return suuti;
            } catch (Throwable _) {
                IO.println("longでお願いします");
            }
        }
    }

    public String taiwa(String message) {
        String str = "";
        while (Objects.equals(str, "")) {
            IO.print(message);
            str = scanner.nextLine();
        }
        return str;
    }

    public boolean getYesNo(String message) {
        while (true) {
            String str = taiwa(message);
            if (Objects.equals(str, "y")) {
                return true;
            } else if (Objects.equals(str, "n")) {
                return false;
            }
        }
    }
}
