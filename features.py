"""Interpretable English review features. The browser uses the same rules."""

from math import sqrt, tanh

# Relative strengths of common opinion words. No phrase maps to a movie rating.
GROUPS = {
    3: """adore adored all_time_favorite amazing amazingly awe_inspiring awesome beautifully best
        blew_me_away blown_away breath_taking breathtaking brilliant brilliantly
        excellence excellent exceptional exceptionally extraordinary fabulous fantastic
        favorite favourite first_rate flawless flawlessly funniest genius greatest
        heartwarming highly_recommend highly_recommended iconic incredible
        life_changing love loved magnificent marvellous marvelous masterclass masterful
        masterpiece masterpieces mesmerising mesmerizing mind_blowing mindblowing
        must_see must_watch outstanding perfect perfection perfectly phenomenal
        remarkable remarkably sensational spectacular stunning sublime superb terrific
        timeless top_notch unforgettable unmissable unparalleled wonderful""",
    2: """beautiful breathtakingly captivating charming classic clever compelling convincing
        creative delight delightful elegant emotional engaging enjoy enjoyable enjoyed
        entertained entertaining entertains exciting fascinating gorgeous great
        great_fun gripping heartfelt hilarious immersive impactful impressive
        innovative inspired inspiring intelligent joy memorable moving
        pleasantly_surprised poignant powerful profound realistic recommend recommended
        refreshing rewatchable riveting satisfying special thoughtful thrilled
        thrilling touching underrated unique well_acted well_done well_made
        well_written worth_it worth_seeing worth_the_watch worth_watching worthwhile""",
    1: """believable decent delivers effective fine fond fresh fun funny good good_enough happy
        interesting intriguing like_it like_this liked nice original pleasant pleasing
        promising rewatch smart solid strong stylish succeeds surprised surprising
        sweet sympathetic warm witty worth""",
    -1: """average bland cheap cheesy cliche cliched clumsy complain confusing conventional
        could_be_better dated dragged dragged_on falls_short fell_short flat flawed
        flaws forced forgettable formulaic generic inconsistent lacking lacks lengthy
        limited mediocre meh messy misses mixed no_reason ok okay overlong predictable
        repetitive rushed shallow silly simplistic slow stale thin too_long
        underwhelmed underwhelming uneven unfortunately unnecessary unoriginal
        unrealistic watchable weak weakness""",
    -2: """annoying avoid bad badly bored boredom boring cringe cringeworthy cringey disappoint
        disappointed disappointing disappointment disappoints dislike disliked
        dissatisfied dull dumb embarrassing empty failed fails failure fell_asleep
        frustrating incoherent inferior irritating lackluster lacklustre lame lazy
        let_down letdown lifeless mess missable no_plot no_sense no_story nonsense
        nonsensical nothing_special overhyped overrated painful painfully pitiful
        pointless poor poorly pretentious regret ridiculous ruined ruins sloppy stupid
        stupidly tedious unbearably unfunny uninspired uninteresting waste wasted
        wasting weakest worse""",
    -3: """abysmal appalling atrocious atrocity avoid_at_all_costs awful disaster disastrous
        disgusting do_not_watch dreadful garbage hate hated horrendous horrible horrid
        horrifically insult insulting junk loathe miserable offensive pathetic rubbish
        stay_away sucked sucks terrible terribly torturous trash unbearable unwatchable
        waste_of_money waste_of_space waste_of_time wasted_my_time worst worthless""",
}
OPINIONS = {word: score for score, words in GROUPS.items() for word in words.split()}

NEGATE = set("not no never cannot cant wont dont doesnt didnt wasnt isnt arent wouldnt couldnt shouldnt hardly barely without neither nor".split())
BOOST = set("absolutely very really extremely truly totally so incredibly highly quite completely utterly particularly especially super exceptionally".split())
SOFTEN = set("slightly somewhat pretty fairly rather little bit kinda almost less".split())
BRIDGE = BOOST | SOFTEN | set("that this all at much the even as nearly any single".split())
FILLER = set("the of and is was it in on for to be are were an that this its have has had as by you from with at they we he she me him them his her or".split())
FEATURES = ["balance", "strong_balance", "positive", "negative", "strong_positive",
            "strong_negative", "density", "both_sides", "ending"]

def rules():
    return {"opinions": OPINIONS, "negate": sorted(NEGATE), "boost": sorted(BOOST),
            "soften": sorted(SOFTEN), "bridge": sorted(BRIDGE), "filler": sorted(FILLER),
            "features": FEATURES}


def extract(text):
    """Input is the cleaned text from data.py. Return tokens for TF-IDF, plus tone features."""
    words = text.split()
    tokens, opinions = [], []
    i = 0
    while i < len(words):
        word = words[i]
        # Use each expression once, preferring the longest matching phrase.
        for size in (4, 3, 2, 1):
            if i + size > len(words):
                continue
            term = "_".join(words[i:i + size])
            value = OPINIONS.get(term)
            if value is not None:
                break
        if value is None:
            if word not in FILLER:
                tokens.append(word)
            i += 1
            continue

        # 'not very good' and 'not bad' reverse the opinion with a Smaller magnitude.
        factor = 1.0
        for back in range(i - 1, max(-1, i - 5), -1):
            prev = words[back]
            if prev in NEGATE:
                factor = -0.78
                term = "neg_" + term
                break
            if prev not in BRIDGE:
                break
            if prev in BOOST:
                factor = 1.2
            if prev in SOFTEN:
                factor = 0.68
        opinions.append(float(value) * factor)
        tokens.append(term)
        i += size

    pos = sum(max(v, 0) for v in opinions)
    neg = sum(max(-v, 0) for v in opinions)
    big_pos = sum(v >= 2.8 for v in opinions)
    big_neg = sum(v <= -2.8 for v in opinions)
    last = opinions[-3:]
    # Bounded features keep a short review and a long one on comparable scales.
    features = [
        (pos - neg) / (pos + neg + 2),
        (big_pos - big_neg) / (big_pos + big_neg + 1),
        tanh(pos / 5), tanh(neg / 5),
        tanh(big_pos / 2), tanh(big_neg / 2),
        tanh((pos - neg) / sqrt(len(words) + 8)),
        tanh(min(pos, neg) / 4),
        sum(last) / (sum(abs(v) for v in last) + 2),
    ]
    return " ".join(tokens), features
