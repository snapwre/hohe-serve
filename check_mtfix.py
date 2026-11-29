"""Quick self-check for mtfix.py. Run: python3 check_mtfix.py (no model, no deps)."""
import sys
from datetime import date

import mtfix as f

fails = 0


def eq(name, got, want):
    global fails
    ok = got == want
    fails += not ok
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"\n     got  {got!r}\n     want {want!r}"))


# calendar
eq("eth 2019-1-1", f.eth_to_greg(2019, 1, 1), date(2026, 9, 11))
eq("eth 2000-1-1 (millennium)", f.eth_to_greg(2000, 1, 1), date(2007, 9, 12))
eq("eth pagume 6 in leap 2015", f.eth_to_greg(2015, 13, 6), date(2023, 9, 11))
eq("tahsas 29 2019 (Genna)", f.eth_to_greg(2019, 4, 29), date(2027, 1, 7))
eq("pagume 6 2019", f.eth_to_greg(2019, 13, 6), date(2027, 9, 11))
eq("meskerem 1 2016", f.eth_to_greg(2016, 1, 1), date(2023, 9, 12))
eq("greg to eth Genna 2027", f.greg_to_eth(date(2027, 1, 7)), (2019, 4, 29))
eq("geez year", f.geez_to_int("፳፻፲፱"), 2019)
eq("geez date", f.eth_dates_to_greg("መስከረም ፩ ፳፻፲፱"), ["September 11, 2026"])
eq("numeric-only date skipped", f.eth_dates_to_greg("1/2/2019") + f.greg_dates_to_eth("1/2/2019"), [])
eq("no year skipped", f.greg_dates_to_eth("on September 11"), [])
eq("greg 2026-09-10 to eth", f.greg_to_eth(date(2026, 9, 10)), (2018, 13, 5))
eq("round trip 2027-09-12", f.greg_to_eth(date(2027, 9, 12)), (2020, 1, 1))
# dates in sentences
eq("en date -> eth", f.annotate("The meeting is on September 11, 2026.", "ስብሰባው ነው።", "en->am")[0],
   "ስብሰባው ነው (መስከረም 1 ቀን 2019 ዓ.ም.)።")
eq("am date -> en", f.annotate("መስከረም 1 2019", "Meskerem 1 2019", "am->en")[0],
   "September 11, 2026 (Meskerem 1, 2019 E.C.)")
eq("am date with ቀን and ዓ.ም.", f.eth_dates_to_greg("በጥቅምት 15 ቀን 2018 ዓ.ም. ተወለደ"), ["October 25, 2025"])
eq("bad pagume ignored", f.eth_dates_to_greg("ጳጉሜ 6 2018"), [])
eq("ጥር inside a word ignored", f.eth_dates_to_greg("ጥርጣሬ 12 2018"), [])
# times
eq("am time morning", f.eth_times_to_west("ጠዋት 2 ሰዓት ና"), ["8:00 AM"])
eq("am time evening/half", f.eth_times_to_west("ማታ 3 ሰዓት ተኩል"), ["9:30 PM"])
eq("am time ሰዓት first", f.eth_times_to_west("9 ሰዓት ከሰዓት"), ["3:00 PM"])
eq("am time mismatch left alone", f.eth_times_to_west("ጠዋት 8 ሰዓት"), [])
eq("en time pm", f.west_times_to_eth("Come at 3 PM"), ["ከሰዓት 9 ሰዓት"])
eq("en time 8:30 am", f.west_times_to_eth("at 8:30 a.m."), ["ጠዋት 2 ሰዓት ተኩል"])
eq("en time 12 AM", f.west_times_to_eth("12 AM"), ["ሌሊት 6 ሰዓት"])
# instructions
eq("proverb to english", f.strip_instruction("ሰርገኛ መጣ፣ በርበሬ ቀንጥሱ to english"), ("ሰርገኛ መጣ፣ በርበሬ ቀንጥሱ", "am->en"))
eq("translate: prefix", f.strip_instruction("translate: good morning"), ("good morning", None))
eq("in amharic", f.strip_instruction("good morning, in amharic"), ("good morning", "en->am"))
eq("amharic phrase", f.strip_instruction("ሰላም እንዴት ነህ ወደ እንግሊዝኛ"), ("ሰላም እንዴት ነህ", "am->en"))
eq("english sentence kept", f.strip_instruction("He wrote it in English"), ("He wrote it in English", None))
# repetition
eq("collapse loop", f.collapse_repeats("I'm going to go to the bathroom, I'm going to go to the bathroom, I'm going to go to the bathroom."),
   "I'm going to go to the bathroom.")
eq("keep double", f.collapse_repeats("very very good"), "very very good")
eq("t evening 12 = 6 PM", f.eth_times_to_west("ማታ 12 ሰዓት"), ["6:00 PM"])
eq("t day 6 = noon", f.eth_times_to_west("ቀን 6 ሰዓት"), ["12:00 PM"])
eq("t night 6 = midnight", f.eth_times_to_west("ከሌሊቱ 6 ሰዓት"), ["12:00 AM"])
eq("t night 12 = 6 AM", f.eth_times_to_west("ሌሊት 12 ሰዓት"), ["6:00 AM"])
eq("t quarter", f.eth_times_to_west("ጠዋት 2 ሰዓት ሩብ"), ["8:15 AM"])
eq("t quarter to", f.eth_times_to_west("ጠዋት 3 ሰዓት ሩብ ጉዳይ"), ["8:45 AM"])
eq("t 10 min to", f.eth_times_to_west("ከሰዓት 9 ሰዓት 10 ደቂቃ ጉዳይ"), ["2:50 PM"])
eq("t past", f.eth_times_to_west("ጠዋት 2 ሰዓት ከ10 ደቂቃ"), ["8:10 AM"])
eq("t no period, cue", f.eth_times_to_west("በ3 ሰዓት ና"), ["9:00 AM or 9:00 PM"])
eq("t duration not a time", f.eth_times_to_west("ለ3 ሰዓት ጠበቅኩ"), [])
eq("t 24h", f.west_times_to_eth("meet at 15:00"), ["ከሰዓት 9 ሰዓት"])
eq("t en 3:30 PM", f.west_times_to_eth("3:30 PM"), ["ከሰዓት 9 ሰዓት ተኩል"])
print("FAILED" if fails else "all passed", fails)
sys.exit(1 if fails else 0)
